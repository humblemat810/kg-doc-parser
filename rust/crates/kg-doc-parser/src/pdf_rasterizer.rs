//! PDF rasterization for the OCR workflow.
//!
//! Mirrors the built-in rasterizer in
//! kg_doc_parser/workflow_ingest/ocr_pdf_rendering.py: every PDF page is
//! rendered to PNG through Poppler's pdftoppm at a fixed DPI, and the
//! reported configuration fingerprint captures every process-level option
//! that can change rendered bytes.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use crate::runners::PdfRasterizer;

pub const DEFAULT_PDF_DPI: u32 = 200;
pub const POPPLER_PATH_ENV: &str = "POPPLER_PATH";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdfRasterizerBackend {
    Poppler,
}

impl PdfRasterizerBackend {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_lowercase().as_str() {
            "poppler" | "pdftoppm" => Ok(Self::Poppler),
            other => bail!("unsupported PDF rasterizer backend: {other}"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Poppler => "poppler",
        }
    }
}

/// Locate the pdftoppm executable, honouring POPPLER_PATH first.
pub fn poppler_executable() -> Option<PathBuf> {
    if let Ok(configured) = std::env::var(POPPLER_PATH_ENV) {
        let configured = configured.trim();
        if !configured.is_empty() {
            let candidate = PathBuf::from(configured);
            let executable = if candidate.is_dir() {
                candidate.join(pdftoppm_executable_name())
            } else {
                candidate
            };
            if executable.is_file() {
                return Some(executable);
            }
        }
    }
    which_executable("pdftoppm")
}

fn pdftoppm_executable_name() -> &'static str {
    if cfg!(windows) {
        "pdftoppm.exe"
    } else {
        "pdftoppm"
    }
}

fn which_executable(executable: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|directory| directory.join(executable))
        .find(|candidate| candidate.is_file())
}

#[derive(Debug, Clone)]
pub struct PopplerPdfRasterizer {
    pub dpi: u32,
    pub executable: Option<PathBuf>,
    fingerprint: OnceLock<String>,
}

impl Default for PopplerPdfRasterizer {
    fn default() -> Self {
        Self {
            dpi: DEFAULT_PDF_DPI,
            executable: poppler_executable(),
            fingerprint: OnceLock::new(),
        }
    }
}

impl PopplerPdfRasterizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_dpi(dpi: u32) -> Self {
        Self {
            dpi,
            executable: poppler_executable(),
            fingerprint: OnceLock::new(),
        }
    }

    pub fn backend(&self) -> PdfRasterizerBackend {
        PdfRasterizerBackend::Poppler
    }

    pub fn resolved_executable(&self) -> Result<PathBuf> {
        self.executable
            .clone()
            .or_else(poppler_executable)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "PDF rasterization requires Poppler pdftoppm; install poppler-utils or set {POPPLER_PATH_ENV}"
                )
            })
    }

    /// Build the pdftoppm invocation without running it.
    pub fn command_for(&self, pdf_path: &Path, rendered_dir: &Path) -> Result<Command> {
        let executable = self.resolved_executable()?;
        let prefix = rendered_dir.join("page");
        let mut command = Command::new(executable);
        command
            .arg("-png")
            .arg("-r")
            .arg(self.dpi.to_string())
            .arg(pdf_path)
            .arg(&prefix);
        Ok(command)
    }

    /// Describe every process-level option that can change rendered bytes.
    pub fn configuration_fingerprint(&self) -> String {
        let mut configuration = BTreeMap::new();
        configuration.insert("backend".to_string(), json!("poppler"));
        configuration.insert("dpi".to_string(), json!(self.dpi));
        configuration.insert("fmt".to_string(), json!("png"));
        configuration.insert("rotation".to_string(), json!(0));
        configuration.insert(
            "poppler_identity".to_string(),
            json!(self.poppler_identity()),
        );
        let payload = Value::Object(
            configuration
                .into_iter()
                .collect::<serde_json::Map<String, Value>>(),
        );
        serde_json::to_string(&payload).unwrap_or_else(|_| "poppler".to_string())
    }

    fn poppler_identity(&self) -> String {
        let Some(executable) = self.executable.clone().or_else(poppler_executable) else {
            return "unavailable".to_string();
        };
        let output = Command::new(&executable)
            .arg("-v")
            .output()
            .ok()
            .filter(|output| output.status.success());
        let Some(output) = output else {
            return format!("{}|unavailable", executable.display());
        };
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let version_line = combined
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or("unavailable");
        format!("{}|{version_line}", executable.display())
    }
}

impl PdfRasterizer for PopplerPdfRasterizer {
    fn identity(&self) -> &str {
        self.fingerprint
            .get_or_init(|| self.configuration_fingerprint())
            .as_str()
    }

    fn render_pdf(&self, pdf_path: &Path, rendered_dir: &Path) -> Result<Vec<PathBuf>> {
        if !pdf_path.is_file() {
            bail!("PDF source must be an existing file");
        }
        std::fs::create_dir_all(rendered_dir)?;
        let mut command = self.command_for(pdf_path, rendered_dir)?;
        let output = command
            .output()
            .with_context(|| format!("failed to run pdftoppm for {}", pdf_path.display()))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!(
                "pdftoppm failed for {}: {}",
                pdf_path.display(),
                stderr.trim()
            );
        }
        let mut pages = rendered_pages(rendered_dir)?;
        if pages.is_empty() {
            bail!("PDF rasterizer produced no pages");
        }
        pages.sort_by_key(|path| page_sort_key(path.as_path()));
        Ok(pages)
    }
}

/// Build the PDF rasterizer for one backend selection.
pub fn build_pdf_rasterizer(backend: PdfRasterizerBackend) -> Result<Box<dyn PdfRasterizer>> {
    match backend {
        PdfRasterizerBackend::Poppler => Ok(Box::new(PopplerPdfRasterizer::new())),
    }
}

fn rendered_pages(rendered_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut pages = Vec::new();
    for entry in std::fs::read_dir(rendered_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
        {
            pages.push(path);
        }
    }
    Ok(pages)
}

fn page_sort_key(path: &Path) -> (u64, String) {
    let stem = path
        .file_stem()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or_default();
    let digits = stem
        .chars()
        .rev()
        .take_while(|character| character.is_ascii_digit())
        .collect::<String>()
        .chars()
        .rev()
        .collect::<String>();
    let number = digits.parse::<u64>().unwrap_or(u64::MAX);
    (number, stem.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_supported_backends() {
        assert_eq!(
            PdfRasterizerBackend::parse("poppler").unwrap(),
            PdfRasterizerBackend::Poppler
        );
        assert_eq!(
            PdfRasterizerBackend::parse("PDFTOPPM").unwrap(),
            PdfRasterizerBackend::Poppler
        );
        assert!(PdfRasterizerBackend::parse("imagemagick").is_err());
    }

    #[test]
    fn fingerprint_records_dpi_and_backend() {
        let rasterizer = PopplerPdfRasterizer::with_dpi(200);
        let fingerprint = rasterizer.configuration_fingerprint();
        assert!(fingerprint.contains("\"backend\":\"poppler\""));
        assert!(fingerprint.contains("\"dpi\":200"));
        assert!(fingerprint.contains("\"fmt\":\"png\""));
    }

    #[test]
    fn identity_is_stable_and_matches_configuration() {
        let rasterizer = PopplerPdfRasterizer::with_dpi(150);
        let first = rasterizer.identity().to_string();
        let second = rasterizer.identity().to_string();
        assert_eq!(first, second);
        assert_eq!(first, rasterizer.configuration_fingerprint());
    }

    #[test]
    fn command_uses_png_dpi_and_output_prefix() {
        let temp = tempfile::tempdir().unwrap();
        let fake = temp.path().join("pdftoppm");
        std::fs::write(&fake, b"#!/bin/sh\nexit 0\n").unwrap();
        let rasterizer = PopplerPdfRasterizer {
            dpi: 150,
            executable: Some(fake),
            fingerprint: OnceLock::new(),
        };
        let pdf = temp.path().join("doc.pdf");
        std::fs::write(&pdf, b"%PDF-1.4").unwrap();
        let rendered = temp.path().join("rendered");
        let command = rasterizer.command_for(&pdf, &rendered).unwrap();
        let args: Vec<_> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().to_string())
            .collect();
        assert_eq!(args[0], "-png");
        assert_eq!(args[1], "-r");
        assert_eq!(args[2], "150");
        assert!(args[3].ends_with("doc.pdf"));
        assert!(args[4].ends_with("page"));
    }

    #[test]
    fn missing_executable_reports_poppler_requirement() {
        let rasterizer = PopplerPdfRasterizer {
            dpi: 200,
            executable: None,
            fingerprint: OnceLock::new(),
        };
        let temp = tempfile::tempdir().unwrap();
        let pdf = temp.path().join("doc.pdf");
        std::fs::write(&pdf, b"%PDF-1.4").unwrap();
        if poppler_executable().is_none() {
            let error = rasterizer
                .render_pdf(&pdf, &temp.path().join("rendered"))
                .unwrap_err()
                .to_string();
            assert!(error.contains("pdftoppm"));
        }
    }

    #[test]
    fn sorts_rendered_pages_numerically() {
        let temp = tempfile::tempdir().unwrap();
        for name in ["page-10.png", "page-2.png", "page-1.png"] {
            std::fs::write(temp.path().join(name), b"png").unwrap();
        }
        let mut pages = rendered_pages(temp.path()).unwrap();
        pages.sort_by_key(|path| page_sort_key(path.as_path()));
        let names: Vec<_> = pages
            .iter()
            .map(|path| path.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        assert_eq!(names, vec!["page-1.png", "page-2.png", "page-10.png"]);
    }
}
