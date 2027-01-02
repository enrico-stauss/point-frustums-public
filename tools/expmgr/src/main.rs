//! expmgr: experiment manager for point-frustums.
//!
//! `expmgr serve` runs the server (scheduler + web UI + API); every other subcommand is a client of the API (JSON
//! output, for scripts and agents). See tools/expmgr/README.md.

use expmgr::{api, app, cli, db, settings};

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

/// Where a coding agent finds what it has to know: whoever has only the binary sees it here
const AGENTS: &str = "For coding agents, each a complete guide with an example:
  expmgr view-spec     log data of any kind from a training and show it with a custom view
  expmgr plugin-spec   let expmgr start and stop the machines of a provider";

#[derive(Parser)]
#[command(name = "expmgr", version, about = "Experiment manager: worktree per experiment, start queue, metrics, web UI", after_help = AGENTS)]
struct Args {
    /// The repository (main checkout or any of its worktrees); default: the current directory
    #[arg(long, global = true, env = "EXPMGR_REPO")]
    repo: Option<PathBuf>,
    /// The server address for client commands (another machine's: see `login`)
    #[arg(long, global = true, env = "EXPMGR_URL", default_value = "http://127.0.0.1:8770")]
    url: String,
    /// How long client commands with --wait wait for their job, in seconds (default: until it ends)
    #[arg(long, global = true, env = "EXPMGR_WAIT_TIMEOUT")]
    wait_timeout: Option<u64>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Write a project that trains at once into this directory (or --repo): expmgr.toml, train.py and its config. Replaces
    /// no file, needs no server, and prints the next commands
    Init {
        #[arg(value_enum)]
        template: cli::init::Template,
    },
    /// Run the server
    Serve {
        /// The address to listen on; 0.0.0.0:8770 for other devices (then give --allow)
        #[arg(long, default_value = "127.0.0.1:8770")]
        bind: String,
        /// Networks other devices may connect from, e.g. 192.168.178.0/24 (repeatable; this machine always may)
        #[arg(long)]
        allow: Vec<String>,
        /// The URL other devices open, for the pairing links (default: this machine's address in its network)
        #[arg(long)]
        public_url: Option<String>,
        /// The user of this machine's CLI key, on a server that several people use (others: `pair --user`)
        #[arg(long)]
        user: Option<String>,
        /// Only this user, and this machine's CLI key, may use --force on another user's experiment (repeatable; default:
        /// everybody may)
        #[arg(long, value_name = "NAME")]
        admin: Vec<String>,
        /// A reverse proxy names the user it logged in with this header (Tailscale-User-Login, X-Webauth-User, ...): its
        /// requests need no pairing. The proxy has to replace what a client sends in it
        #[arg(long, value_name = "HEADER")]
        user_header: Option<String>,
        /// The address or network of that proxy (repeatable; default: this machine)
        #[arg(long, value_name = "NETWORK", requires = "user_header")]
        trusted_proxy: Vec<String>,
        /// Whose experiment starts next when several users wait
        #[arg(long, value_enum, default_value_t)]
        queue_policy: app::QueuePolicy,
        /// Start experiments even while a training process that expmgr did not start is running
        #[arg(long)]
        no_block_on_external: bool,
        /// The expmgr Python package directory (default: the one next to the sources this binary was built from)
        #[arg(long)]
        pylib: Option<PathBuf>,
        /// Python interpreter (default: project.python of expmgr.toml, else <repo>/.venv/bin/python; on Windows
        /// <repo>/.venv/Scripts/python.exe)
        #[arg(long)]
        python: Option<PathBuf>,
        /// Skip the import of the legacy TensorBoard runs at startup
        #[arg(long)]
        no_import: bool,
        /// A preview next to the real server (e.g. --bind 0.0.0.0:8771): shows a snapshot of the real state's database
        /// (taken at start into <state>/preview, unless --state is given) and the real runs and data, starts nothing
        /// (no queue, no jobs, no import) and refuses every request that changes something but logging in
        #[arg(long)]
        read_only: bool,
        /// expmgr's state directory (default: project.state of expmgr.toml, else <repo>/training_logs/expmgr); a
        /// separate state makes a separate instance
        #[arg(long)]
        state: Option<PathBuf>,
        /// Where experiment worktrees and run directories are created (default: project.experiments of expmgr.toml, else
        /// <repo>/training_logs/experiments)
        #[arg(long)]
        experiments: Option<PathBuf>,
        /// A rehearsal of trainings on hosts: every host is a directory of this machine (its workdir), reached
        /// without ssh, so that a host's runs, pulls and pages are tried out with no machine besides this one
        #[arg(long, hide = true)]
        hosts_local_root: Option<PathBuf>,
    },
    /// Pair a device (browser): a one-time code, valid for 10 minutes, with login links and a QR code
    Pair {
        /// A name for the device (default: from its browser, e.g. "iPhone · Safari")
        #[arg(long, default_value = "")]
        label: String,
        /// Whose device it is: a name, or an e-mail address (default: nobody's)
        #[arg(long)]
        user: Option<String>,
    },
    /// Use the server at URL from this machine: redeems a pairing code made next to the server (`expmgr pair`) and keeps
    /// the session in the user's configuration directory
    Login {
        #[arg(value_name = "URL")]
        server: String,
        /// Asked for if not given
        code: Option<String>,
    },
    /// End the session of `login` and forget it
    Logout {
        #[arg(value_name = "URL")]
        server: String,
    },
    /// Log in the browser of this machine: opens the UI with a fresh pairing code (a server on another machine: its login
    /// page)
    #[command(alias = "url")]
    Open,
    /// Print read-only credentials for a bucket prefix as an AWS `credential_process` does (jobs that read a run's bucket
    /// stream call it; it prints a secret)
    #[command(name = "r2-credentials", hide = true)]
    R2Credentials {
        /// s3://bucket/prefix
        root: String,
        #[arg(long)]
        security: PathBuf,
        #[arg(long)]
        api: String,
    },
    /// Plugins that start and stop hosts' machines at a provider: test, install, update, list, check, remove. Only on the
    /// server's machine; a running server takes a change at once. How to write one: `expmgr plugin-spec`
    Plugin {
        /// The server's state directory (default: as for `serve`)
        #[arg(long)]
        state: Option<PathBuf>,
        /// The interpreter that `{python}` stands for; give it if the server was started with one
        #[arg(long)]
        python: Option<PathBuf>,
        #[command(subcommand)]
        command: cli::PluginCommand,
    },
    /// Print how a project logs data of any kind and shows it with a custom view, as a skill for a coding agent:
    /// expmgr view-spec > .claude/skills/expmgr-view/SKILL.md
    ViewSpec,
    /// Print how to write a plugin that starts and stops a provider's machines, as a skill for a coding agent:
    /// expmgr plugin-spec > .claude/skills/expmgr-plugin/SKILL.md
    PluginSpec,
    #[command(flatten)]
    Client(cli::ClientCommand),
}

fn main() -> Result<()> {
    // The waiter and the break helper of the Windows executor: plain processes, before any runtime or logging
    #[cfg(windows)]
    if let Some(code) = expmgr::executor::local::windows::helper_main(&std::env::args_os().collect::<Vec<_>>()) {
        std::process::exit(code);
    }
    // The commands run on this thread (`block_on`): on Windows its stack is 1 MB, which the CLI's futures overflow;
    // give them the 8 MB of a Unix main thread
    #[cfg(windows)]
    return std::thread::Builder::new().stack_size(8 << 20).spawn(run)?.join().unwrap_or_else(|p| std::panic::resume_unwind(p));
    #[cfg(not(windows))]
    run()
}

#[tokio::main]
async fn run() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "expmgr=info".into()))
        .init();
    let args = Args::parse();
    // These need no repository
    if let Command::ViewSpec = args.command {
        print!("{}", expmgr::views::SPEC);
        return Ok(());
    }
    if let Command::PluginSpec = args.command {
        print!("{}", expmgr::plugins::SPEC);
        return Ok(());
    }
    if let Command::R2Credentials { root, security, api } = args.command {
        let scope = expmgr::r2::Scope::of(&root).ok_or_else(|| anyhow::anyhow!("{root}: not an s3:// location"))?;
        println!("{}", expmgr::r2::Minter { security, api }.mint(&scope).await?.process_json);
        return Ok(());
    }
    let cwd = std::env::current_dir()?;
    if let Command::Init { template } = args.command {
        let expmgr = std::env::args().next().unwrap_or_else(|| "expmgr".into());
        print!("{}", cli::init::init(template, args.repo.as_deref().unwrap_or(&cwd), &expmgr)?);
        return Ok(());
    }
    let dir = args.repo.as_deref().unwrap_or(&cwd);
    // A client speaks HTTP only; the repository just finds the key of a server on this machine
    let client = || anyhow::Ok(cli::Client::new(&args.url, &cli::login::credential(&args.url, dir)?));
    match args.command {
        Command::Serve { bind, allow, public_url, user, admin, user_header, trusted_proxy, queue_policy, no_block_on_external, pylib, python, no_import, read_only, state, experiments, hosts_local_root } => {
            let mut settings = settings::Settings::new(&settings::main_checkout(dir)?)?;
            settings.hosts_local_root = hosts_local_root.map(|p| expmgr::files::canonicalize(&p)).transpose()?;
            if let Some(p) = state {
                std::fs::create_dir_all(&p)?;
                settings.state = expmgr::files::canonicalize(&p)?;
            } else if read_only {
                // The preview's own state: a snapshot of the real database (its queue, experiments, jobs), the real
                // state untouched; logins of the preview are its own
                let real = settings.db_path();
                settings.state = settings.state.join("preview");
                std::fs::create_dir_all(&settings.state)?;
                if real.exists() {
                    db::snapshot(&real, &settings.db_path())?;
                }
            }
            if read_only {
                settings.read_only = true;
                settings.caffeinate = false;
            }
            if let Some(p) = experiments {
                std::fs::create_dir_all(&p)?;
                settings.experiments = expmgr::files::canonicalize(&p)?;
            }
            settings.allow = allow.iter().map(|a| a.parse()).collect::<Result<_>>()?;
            settings.public_url = public_url;
            settings.user = user.map(|u| expmgr::users::user_name(&u)).transpose()?;
            settings.admins = admin.iter().map(|a| expmgr::users::user_name(a)).collect::<Result<_>>()?;
            settings.user_header = user_header.map(|h| h.parse().with_context(|| format!("--user-header {h}"))).transpose()?;
            if !trusted_proxy.is_empty() {
                settings.trusted_proxies = trusted_proxy.iter().map(|n| n.parse()).collect::<Result<_>>()?;
            }
            settings.queue_policy = queue_policy;
            settings.bind = bind.clone();
            let loopback = bind.starts_with("127.") || bind.starts_with("[::1]") || bind.starts_with("localhost:");
            if !loopback && settings.allow.is_empty() {
                anyhow::bail!("--bind {bind} listens beyond this machine: give the networks devices connect from with --allow (e.g. --allow 192.168.178.0/24)");
            }
            if no_block_on_external {
                settings.block_on_external = false;
            }
            if let Some(p) = pylib {
                settings.pylib = expmgr::files::canonicalize(&p)?;
            }
            if let Some(p) = python {
                settings.python = p;
            }
            serve(settings, &bind, !no_import && !read_only).await
        }
        Command::Init { .. } | Command::R2Credentials { .. } | Command::ViewSpec | Command::PluginSpec => unreachable!("handled above"),
        // Written and tested where there may be no repository yet: its interpreter only if there is one
        Command::Plugin { python, command: cli::PluginCommand::Test(test), .. } => {
            let own = || settings::Settings::new(&settings::main_checkout(dir).ok()?).ok().map(|s| s.python).filter(|p| p.exists());
            let python = python.or_else(own).unwrap_or_else(|| if cfg!(windows) { "python" } else { "python3" }.into());
            test.run(&python).await
        }
        Command::Plugin { state, python, command } => {
            let mut settings = settings::Settings::new(&settings::main_checkout(dir)?)?;
            if let Some(p) = state {
                settings.state = expmgr::files::canonicalize(&p).with_context(|| format!("no state directory {}", p.display()))?;
            }
            if let Some(p) = python {
                settings.python = p;
            }
            command.run(&settings).await
        }
        Command::Login { server, code } => cli::login::login(&server, code),
        Command::Logout { server } => cli::login::logout(&server),
        Command::Open => {
            let mut url = args.url.trim_end_matches('/').to_string();
            if cli::login::is_local(&url) {
                let c = client()?;
                // The browser of whoever has the key
                let me = &c.get("/api/sessions")?["user"];
                let p = c.send("POST", "/api/pair", Some(serde_json::json!({"label": "", "user": me})))?;
                url += &format!("/login?code={}", p["code"].as_str().unwrap_or(""));
            } else {
                println!("a browser that is not paired yet needs a code: run expmgr pair on the server's machine");
            }
            // The default browser (Windows: explorer hands a URL to it; Linux: xdg-open)
            let opener = if cfg!(windows) {
                "explorer"
            } else if cfg!(target_os = "macos") {
                "open"
            } else {
                "xdg-open"
            };
            std::process::Command::new(opener).arg(&url).status()?;
            println!("opened {}", args.url);
            Ok(())
        }
        Command::Pair { label, user } => {
            let p = client()?.send("POST", "/api/pair", Some(serde_json::json!({"label": label, "user": user})))?;
            if user.is_some() && p.get("user").is_none() {
                anyhow::bail!("this server is too old for --user: restart it with this version, then pair again");
            }
            let whose = p["user"].as_str().map(|u| format!(" for {u}")).unwrap_or_default();
            println!("Pairing code {}{whose}  (one device, valid for 10 minutes; for this Mac's browser: expmgr open)\n", p["code"].as_str().unwrap_or(""));
            for u in p["urls"].as_array().into_iter().flatten() {
                println!("  {:<30} {}", u["kind"].as_str().unwrap_or(""), u["url"].as_str().unwrap_or(""));
            }
            println!("\nThe expmgr CLI of another machine: expmgr login URL CODE, with the first link up to its port as the URL");
            println!("Scan with the phone (the first link), or open /login there and type the code:\n");
            println!("{}", p["qr_text"].as_str().unwrap_or(""));
            Ok(())
        }
        Command::Client(command) => {
            command.run(&client()?.with_wait_timeout(args.wait_timeout))
        }
    }
}

async fn serve(settings: settings::Settings, bind: &str, import: bool) -> Result<()> {
    if settings.caffeinate && !settings.read_only {
        keep_awake();
    }
    // Before anything touches the state: refuse a second server on it, and a taken port
    let _lock = settings::lock_state(&settings.state)?;
    let listener = tokio::net::TcpListener::bind(bind).await?;
    let app = app::App::new(settings)?;
    if !app.settings.read_only {
        let seeded = app.seed_ext_cache().await.unwrap_or(0);
        tracing::info!("extension cache: {seeded} new entries from existing worktrees");
    }
    if import {
        let a = app.clone();
        tokio::spawn(async move {
            match a.import(None, true).await {
                Ok(v) => tracing::info!("imported legacy runs: {}", v.as_array().map_or(0, |x| x.len())),
                Err(e) => tracing::error!("import: {e:#}"),
            }
        });
    }
    if app.settings.read_only {
        tracing::info!("read-only preview: no scheduler, no jobs, no changes");
    } else {
        tokio::spawn(app.clone().scheduler());
    }
    let allowed: Vec<String> = app.settings.allow.iter().map(|n| n.to_string()).collect();
    tracing::info!("listening on http://{bind}  (other devices from: {})  pair a device: expmgr pair",
        if allowed.is_empty() { "none".into() } else { allowed.join(", ") });
    let service = api::router(app).into_make_service_with_connect_info::<std::net::SocketAddr>();
    axum::serve(listener, service).with_graceful_shutdown(shutdown()).await?;
    Ok(())
}

/// Keep the machine awake (also with the lid closed, on AC) for as long as the server runs: the trainings hold their
/// own assertion, but between two of them, after a stop or with an empty queue the machine would sleep and take the
/// server (and the queue) with it. caffeinate exits by itself when the server process does (-w).
fn keep_awake() {
    let pid = std::process::id().to_string();
    match std::process::Command::new("/usr/bin/caffeinate").args(["-i", "-s", "-w", &pid]).spawn() {
        Ok(child) => tracing::info!("keeping the machine awake while the server runs (caffeinate pid {})", child.id()),
        Err(e) => tracing::warn!("caffeinate: {e}: the machine may sleep while no training runs"),
    }
}

async fn shutdown() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("shutting down (running experiments continue and are adopted at the next start)");
}
