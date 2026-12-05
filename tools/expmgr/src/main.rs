//! expmgr: experiment manager for point-frustums.
//!
//! `expmgr serve` runs the server (scheduler + web UI + API); every other subcommand is a client of the API (JSON
//! output, for scripts and agents). See tools/expmgr/README.md.

use expmgr::{api, app, cli, settings};

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "expmgr", version, about = "Experiment manager: worktree per experiment, start queue, metrics, web UI")]
struct Args {
    /// The repository (main checkout or any of its worktrees); default: the current directory
    #[arg(long, global = true, env = "EXPMGR_REPO")]
    repo: Option<PathBuf>,
    /// The server address for client commands
    #[arg(long, global = true, env = "EXPMGR_URL", default_value = "http://127.0.0.1:8770")]
    url: String,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the server
    Serve {
        #[arg(long, default_value = "127.0.0.1:8770")]
        bind: String,
        /// Start experiments even while a training process that expmgr did not start is running
        #[arg(long)]
        no_block_on_external: bool,
        /// The expmgr Python package directory (default: the one next to the sources this binary was built from)
        #[arg(long)]
        pylib: Option<PathBuf>,
        /// Python interpreter (default: <repo>/.venv/bin/python)
        #[arg(long)]
        python: Option<PathBuf>,
        /// Skip the import of the legacy TensorBoard runs at startup
        #[arg(long)]
        no_import: bool,
        /// expmgr's state directory (default: <repo>/training_logs/expmgr); a separate state makes a separate instance
        #[arg(long)]
        state: Option<PathBuf>,
        /// Where experiment worktrees and run directories are created (default: <repo>/training_logs/experiments)
        #[arg(long)]
        experiments: Option<PathBuf>,
    },
    /// Print the login URL (with the token) of the server
    Url,
    #[command(flatten)]
    Client(cli::ClientCommand),
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "expmgr=info".into()))
        .init();
    let args = Args::parse();
    let cwd = std::env::current_dir()?;
    let repo = settings::main_checkout(args.repo.as_deref().unwrap_or(&cwd))?;
    let mut settings = settings::Settings::new(&repo)?;
    match args.command {
        Command::Serve { bind, no_block_on_external, pylib, python, no_import, state, experiments } => {
            if let Some(p) = state {
                std::fs::create_dir_all(&p)?;
                settings.state = p.canonicalize()?;
            }
            if let Some(p) = experiments {
                std::fs::create_dir_all(&p)?;
                settings.experiments = p.canonicalize()?;
            }
            if no_block_on_external {
                settings.block_on_external = false;
            }
            if let Some(p) = pylib {
                settings.pylib = p.canonicalize()?;
            }
            if let Some(p) = python {
                settings.python = p;
            }
            serve(settings, &bind, !no_import).await
        }
        Command::Url => {
            println!("{}/login?token={}", args.url.trim_end_matches('/'), settings.token()?);
            Ok(())
        }
        Command::Client(command) => {
            // The token of this repository's server, unless given (e.g. for a server with another --state)
            let token = match std::env::var("EXPMGR_TOKEN") {
                Ok(t) if !t.is_empty() => t,
                _ => settings.token()?,
            };
            let client = cli::Client::new(&args.url, &token);
            command.run(&client)
        }
    }
}

async fn serve(settings: settings::Settings, bind: &str, import: bool) -> Result<()> {
    let app = app::App::new(settings)?;
    let seeded = app.seed_ext_cache().await.unwrap_or(0);
    tracing::info!("extension cache: {seeded} new entries from existing worktrees");
    if import {
        let a = app.clone();
        tokio::spawn(async move {
            match a.import(None, true).await {
                Ok(v) => tracing::info!("imported legacy runs: {}", v.as_array().map_or(0, |x| x.len())),
                Err(e) => tracing::error!("import: {e:#}"),
            }
        });
    }
    tokio::spawn(app.clone().scheduler());
    let listener = tokio::net::TcpListener::bind(bind).await?;
    tracing::info!("listening on http://{bind}  (login: expmgr url)");
    axum::serve(listener, api::router(app)).with_graceful_shutdown(shutdown()).await?;
    Ok(())
}

async fn shutdown() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("shutting down (running experiments continue and are adopted at the next start)");
}
