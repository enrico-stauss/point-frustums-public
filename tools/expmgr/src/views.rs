//! Custom views: how a project shows its artifacts (README, Custom views). A view is a directory
//! `.expmgr/views/<id>/` of the main checkout with a `manifest.json` and one self-contained file, read at each request:
//! an edit shows after a reload of the page. Its code comes from the project and its data from a run, so it is
//! never served in the origin of the UI: see `CSP`.

use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::files;

pub const DIR: &str = ".expmgr/views";

/// The headers' policy of a view's document. `sandbox` gives it an origin of its own even if it is opened in a tab, so
/// it has no cookies, no API and no page around it; it runs what is in the document and loads nothing. What a frame
/// navigates to is up to the page around it (`index` in api/assets.rs)
pub const CSP: &str = "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; \
    img-src data: blob:; media-src data: blob:; font-src data:; base-uri 'none'; form-action 'none'";

/// What the page and the view say to each other, the view's side
const CLIENT: &str = include_str!("../web/viewclient.js");

/// All that a coding agent needs to write a view and what logs its data (`expmgr view-spec`), with the example of
/// view-spec/ in it
pub const SPEC: &str = include_str!("../view-spec/SKILL.md");

/// `<project>/<name>@v<version>`: MEDIA_TYPE of python/expmgr/artifacts.py
const MEDIA_TYPE: &str = "[a-z0-9][a-z0-9._-]{0,63}/[a-z0-9][a-z0-9._-]{0,63}@v[1-9][0-9]{0,3}";
const ID: &str = "[a-z0-9][a-z0-9_-]{0,63}";
const VIEWS_MAX: usize = 100;
const MANIFEST_BYTES: u64 = 64 << 10;
const ENTRY_BYTES: u64 = 5 << 20;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    /// The directory's name
    id: String,
    title: String,
    /// What it shows
    media_types: Vec<String>,
    /// Whether it takes the compared runs as well
    #[serde(default)]
    supports_compare: bool,
    /// An .html document or a .js file (which gets an empty one)
    #[serde(default = "index")]
    entry: String,
}

fn index() -> String {
    "index.html".into()
}

/// All views; a broken one has only its `id` and the `error`
pub fn list(repo: &Path) -> Vec<Value> {
    let entries = std::fs::read_dir(repo.join(DIR)).into_iter().flatten().flatten();
    let mut ids: Vec<String> = entries.filter(|e| e.path().is_dir()).map(|e| e.file_name().to_string_lossy().into()).collect();
    ids.sort();
    ids.truncate(VIEWS_MAX);
    let view = |id: &String| match load(repo, id) {
        Ok((m, _)) => json!({"id": id, "title": m.title, "media_types": m.media_types, "supports_compare": m.supports_compare, "error": null}),
        Err(e) => json!({"id": id, "error": format!("{e:#}")}),
    };
    ids.iter().map(view).collect()
}

/// The document of a view: its file behind the client script
pub fn document(repo: &Path, id: &str) -> Result<String> {
    Ok(load(repo, id)?.1)
}

fn load(repo: &Path, id: &str) -> Result<(Manifest, String)> {
    ensure!(full_match(ID, id), "a view's directory is named in lower case letters, digits, - and _, not {id:?}");
    let own = files::canonicalize(repo)?.join(DIR).join(id);
    let dir = files::canonicalize(&own).with_context(|| format!("no view {id} in {DIR}"))?;
    ensure!(dir == own, "{DIR}/{id} is a link: a view's directory is one of the repository");
    let m: Manifest = serde_json::from_str(&read(&dir, "manifest.json", MANIFEST_BYTES)?).context("manifest.json")?;
    ensure!(m.id == id, "manifest.json: id is {:?}, but the directory is {id}", m.id);
    ensure!(!m.media_types.is_empty(), "manifest.json: media_types names no media type");
    for t in &m.media_types {
        ensure!(full_match(MEDIA_TYPE, t), "manifest.json: the media type {t:?} is not <project>/<name>@v<version> in lower case");
    }
    let text = read(&dir, &m.entry, ENTRY_BYTES)?;
    let html = match m.entry.rsplit_once('.') {
        Some((_, "html")) => page(&text),
        Some((_, "js")) => {
            let lower = text.to_ascii_lowercase();
            ensure!(!lower.contains("</script") && !lower.contains("<!--"), "{}: write </script as <\\/script and <!-- as <\\!--, they end or change the script", m.entry);
            page(&format!("<body><script>\n{text}\n</script>"))
        }
        _ => anyhow::bail!("manifest.json: entry is an .html or a .js file, not {:?}", m.entry),
    };
    Ok((m, html))
}

/// A file of a view: neither `..`, nor an absolute path, nor a link leads out of its directory (`dir`, canonical)
fn read(dir: &Path, name: &str, max: u64) -> Result<String> {
    let path = files::canonicalize(&dir.join(name)).with_context(|| format!("no file {name}"))?;
    ensure!(path.starts_with(dir) && path.is_file(), "{name} is no file in the view's directory");
    let mut text = String::new();
    std::fs::File::open(path)?.take(max + 1).read_to_string(&mut text).with_context(|| name.to_string())?;
    ensure!(text.len() as u64 <= max, "{name} has over {} kB", max >> 10);
    Ok(text)
}

/// The view's HTML with the client script as the first thing that runs, behind the doctype (else the page would be drawn
/// in quirks mode)
fn page(html: &str) -> String {
    let html = html.trim_start_matches('\u{feff}').trim_start();
    let doctype = html.get(..9).is_some_and(|s| s.eq_ignore_ascii_case("<!doctype"));
    let rest = html.split_once('>').filter(|_| doctype).map_or(html, |(_, rest)| rest);
    format!("<!doctype html><meta charset=\"utf-8\"><meta name=\"color-scheme\" content=\"light dark\">\n<script>\n{CLIENT}</script>\n{rest}")
}

fn full_match(pattern: &str, text: &str) -> bool {
    crate::manifest::full_match_regex(pattern).expect("a valid pattern").is_match(text)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    const GOOD: &str = r#"{"id": "v", "title": "V", "media_types": ["toy/table@v1"], "entry": "view.js"}"#;

    /// A repository with the view `v`: its files by name
    fn repo(view: &[(&str, &str)]) -> tempfile::TempDir {
        let repo = tempfile::tempdir().unwrap();
        let dir = repo.path().join(DIR).join("v");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(repo.path().join("secret.js"), "SECRET").unwrap();
        for (name, text) in view {
            std::fs::write(dir.join(name), text).unwrap();
        }
        repo
    }

    #[test]
    fn a_broken_view_says_what_is_wrong() {
        let big = "x".repeat(ENTRY_BYTES as usize + 1);
        let with = |from: &str, to: &str| GOOD.replace(from, to);
        let absolute = std::env::current_exe().unwrap().display().to_string().replace('\\', "/");
        for (manifest, script, error) in [
            ("{", Some(""), "manifest.json: EOF"),
            (&with("\"entry\"", "\"entri\""), Some(""), "unknown field `entri`"),
            (&with("\"title\": \"V\", ", ""), Some(""), "missing field `title`"),
            (&with("\"v\"", "\"w\""), Some(""), "id is \"w\", but the directory is v"),
            (&with("[\"toy/table@v1\"]", "[]"), Some(""), "names no media type"),
            (&with("table@v1", "table"), Some(""), "\"toy/table\" is not"),
            (GOOD, None, "no file view.js"),
            (GOOD, Some(&big), "view.js has over 5120 kB"),
            (GOOD, Some("a = '</SCRIPT>'"), "write </script as"),
            (&with("view.js", "manifest.json"), Some(""), "entry is an .html or a .js file"),
            (&with("view.js", "../../../secret.js"), Some(""), "no file in the view's directory"),
            (&with("view.js", &absolute), Some(""), "no file in the view's directory"),
            (&with("view.js", "."), Some(""), "no file in the view's directory"),
        ] {
            let files: Vec<(&str, &str)> = [("manifest.json", manifest)].into_iter().chain(script.map(|s| ("view.js", s))).collect();
            let repo = repo(&files);
            let found = list(repo.path());
            assert_eq!((found.len(), &found[0]["id"], &found[0]["title"]), (1, &json!("v"), &Value::Null), "{manifest}");
            assert!(found[0]["error"].as_str().unwrap().contains(error), "{error}: {}", found[0]["error"]);
            assert!(document(repo.path(), "v").is_err());
        }
        assert_eq!(list(tempfile::tempdir().unwrap().path()), Vec::<Value>::new(), "a project without views");
    }

    #[test]
    fn an_id_names_a_directory_of_the_views_only() {
        let repo = repo(&[("manifest.json", GOOD), ("view.js", "let a;")]);
        assert!(document(repo.path(), "v").is_ok());
        let absolute = repo.path().join(DIR).join("v").display().to_string();
        assert!(document(repo.path(), "w").unwrap_err().to_string().starts_with("no view w"));
        for id in ["", ".", "..", "../views/v", "v/", "v/../v", "V", "v\0", absolute.as_str()] {
            assert!(document(repo.path(), id).unwrap_err().to_string().starts_with("a view's directory is named"), "{id:?}");
        }
    }

    /// A linked file or view directory that leads out of the view (where the system allows links)
    #[test]
    fn a_link_leads_nowhere() {
        let repo = repo(&[("manifest.json", GOOD)]);
        let views = repo.path().join(DIR);
        let copied = files::link(&repo.path().join("secret.js"), &views.join("v/view.js")).unwrap();
        files::link(&views.join("v"), &views.join("w")).unwrap();
        if !copied {
            for id in ["v", "w"] {
                let error = format!("{:#}", document(repo.path(), id).unwrap_err());
                assert!(!error.contains("SECRET") && (error.contains("no file in the view's") || error.contains("is a link")), "{error}");
            }
        }
    }

    #[test]
    fn the_client_script_runs_first() {
        for (html, rest) in [
            ("\u{feff} <!DOCTYPE html>\n<html><b>", "\n<html><b>"),
            ("<p>1 > 0", "<p>1 > 0"),
            ("é", "é"),
        ] {
            let page = page(html);
            assert!(page.starts_with("<!doctype html><meta") && page.matches("octype").count() == 1, "{page}");
            assert!(page.ends_with(&format!("{CLIENT}</script>\n{rest}")), "{page}");
        }
        assert!(!CLIENT.contains("</script"));
    }

    /// Who writes a view with the spec reads no code: its example is the one that test/e2e/test_views.py runs, and its
    /// calls, keys and numbers are those of the code
    #[test]
    fn the_spec_says_what_the_code_does() {
        let [spec, readme, producer, manifest, view] = [
            SPEC,
            include_str!("../README.md"),
            include_str!("../view-spec/heatmap.py"),
            include_str!("../view-spec/heatmap/manifest.json"),
            include_str!("../view-spec/heatmap/index.html"),
        ]
        .map(|text| text.replace("\r\n", "\n"));
        for (language, file) in [("python", producer), ("json", manifest.clone()), ("html", view)] {
            assert!(spec.contains(&format!("\n```{language}\n{file}```\n")), "view-spec/SKILL.md shows another {language} file than view-spec/ has");
        }
        let front: BTreeMap<String, String> = serde_yaml::from_str(spec.split("---\n").nth(1).unwrap()).unwrap();
        assert!(front.keys().eq(["description", "name"]));

        // As the README says it, with every call that a view has
        let table = |text: &str| text.split("\n| Call |").nth(1).unwrap().split("\n\n").next().unwrap().to_string();
        assert_eq!(table(&spec), table(&readme));
        let calls = CLIENT.split("Object.freeze({").nth(1).unwrap().lines().filter_map(|l| Some(l.trim().split_once(": (")?.0));
        assert!(calls.eq(table(&spec).lines().filter_map(|l| Some(l.strip_prefix("| `")?.split_once('(')?.0))));
        // The example has every key of a manifest
        let unknown = serde_json::from_str::<Manifest>(r#"{"": 0}"#).err().unwrap().to_string();
        let keys: BTreeSet<&str> = unknown.split_once("expected one of").unwrap().1.split('`').skip(1).step_by(2).collect();
        assert!(keys.into_iter().eq(serde_json::from_str::<BTreeMap<String, Value>>(&manifest).unwrap().keys()));
        let job = spec.split("```toml\n").nth(1).unwrap().split("```").next().unwrap();
        let project = crate::manifest::Manifest::parse(&format!("[train]\nmodule = \"m\"\nbase_config = \"c\"\n{job}")).unwrap();
        assert!(project.producer("my-project/heatmap@v1").is_some_and(|j| j.kind == "heatmap.make"));

        let number = |text: &str, before: &str| -> u64 {
            let digits: String = text.split_once(before).expect(before).1.chars().take_while(char::is_ascii_digit).collect();
            digits.parse().expect(before)
        };
        let limits = include_str!("../python/expmgr/artifacts.py");
        let words = spec.split_whitespace().collect::<Vec<_>>().join(" ");
        for fact in [
            format!("{} MB per artifact, {} MB per run", number(limits, "(\"ARTIFACT\", "), number(limits, "(\"ARTIFACTS\", ")),
            format!("up to {} characters", number(limits, "KEY_CHARS = ")),
            format!("up to {} bytes", number(limits, "META_BYTES = ")),
            format!("at most {};", number(include_str!("artifacts.rs"), "LIST_MAX: usize = ")),
            format!("up to {} MB", ENTRY_BYTES >> 20),
            format!("after {} s without a request", number(include_str!("../web/js/views.js"), "READY_MS = ") / 1000),
            format!("up to {} more", number(include_str!("../web/js/metrics.js"), "COMPARE_MAX = ")),
            format!("`window.expmgr` (version {})", number(CLIENT, "version: ")),
        ] {
            assert!(words.contains(&fact), "view-spec/SKILL.md does not say: {fact}");
        }
    }

    #[test]
    fn the_writer_and_the_views_know_the_same_media_types() {
        assert!(include_str!("../python/expmgr/artifacts.py").contains(&format!("re.compile(r\"{MEDIA_TYPE}\")")), "change both together");
    }
}
