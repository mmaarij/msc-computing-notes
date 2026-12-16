import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

LATEX_HEADER = r"""
\usepackage{titling}
\usepackage{xcolor}
\usepackage{framed}
\usepackage{fvextra}
\usepackage{graphicx}

% Wrap long lines automatically in all fenced code blocks (both highlighted and plain verbatim)
\fvset{breaklines=true,breakanywhere=true}
\RecustomVerbatimEnvironment{verbatim}{Verbatim}{breaklines=true,breakanywhere=true}
\makeatletter
\@ifundefined{Highlighting}{}{%
  \DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines=true,breakanywhere=true,commandchars=\\\{\}}%
}
\makeatother

% Prevent inline code and long words from overflowing the right margin or table cells
\setlength{\emergencystretch}{3em}

% Allow inline \texttt{...} to break cleanly after punctuation (/, ., :, =, ,, ;, -, ?, &, _, $, \) in XeLaTeX
\newskip\ttbreakskip
\ttbreakskip=0pt plus 0.2em\relax
\XeTeXcharclass`\/=250
\XeTeXcharclass`\.=250
\XeTeXcharclass`\:=250
\XeTeXcharclass`\==250
\XeTeXcharclass`\,=250
\XeTeXcharclass`\;=250
\XeTeXcharclass`\-=250
\XeTeXcharclass`\?=250
\XeTeXcharclass`\&=250
\XeTeXinterchartoks 250 0   = {\hskip\ttbreakskip\allowbreak}
\XeTeXinterchartoks 250 250 = {\hskip\ttbreakskip\allowbreak}

\DeclareRobustCommand{\texttt}[1]{%
  \begingroup
  \ttfamily
  \XeTeXinterchartokenstate=1
  \let\oldtextunderscore\textunderscore
  \renewcommand{\textunderscore}{\oldtextunderscore\hskip\ttbreakskip\allowbreak}%
  \let\oldtextdollar\textdollar
  \renewcommand{\textdollar}{\oldtextdollar\hskip\ttbreakskip\allowbreak}%
  \let\oldtextbackslash\textbackslash
  \renewcommand{\textbackslash}{\oldtextbackslash\hskip\ttbreakskip\allowbreak}%
  #1%
  \endgroup
}

% Define the background color for the box
\definecolor{quote-bg}{HTML}{F1F1F1}

% Redefine the 'quote' environment
\renewenvironment{quote}{
  \vspace{10pt}                % Space ABOVE the box (external)
  \definecolor{shadecolor}{named}{quote-bg}
  \setlength{\FrameSep}{10pt} % Padding INSIDE the box (internal)
  \begin{snugshade}
}{
  \end{snugshade}
  \vspace{5pt}                 % Space BELOW the box (external)
}

% Center Title and Subtitle vertically on Page 1
\pretitle{\begin{center}\vspace*{\fill}\Huge\bfseries}
\posttitle{\end{center}}
\preauthor{\begin{center}\large}
\postauthor{\end{center}\vspace*{\fill}\clearpage}
"""

MERMAID_BLOCK_RE = re.compile(
    r"(?m)^([ \t]*)```mermaid[ \t]*\r?\n(.*?)\r?\n[ \t]*```[ \t]*$",
    re.DOTALL,
)

MERMAID_SCALE = 3
MAX_DIAGRAM_WIDTH_IN = 6.2


def read_png_dimensions(png_path: Path):
    """Read (width, height) in pixels directly from a PNG file header."""
    with open(png_path, "rb") as f:
        header = f.read(24)
    if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", header[16:24])
    return None


def find_browser_executable():
    for candidate in (
        os.environ.get("PUPPETEER_EXECUTABLE_PATH"),
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
    ):
        if not candidate:
            continue
        found = shutil.which(candidate)
        if found:
            return found
    return None


def create_mermaid_configs(work_dir: Path):
    puppeteer_cfg = {"args": ["--no-sandbox", "--disable-setuid-sandbox"]}
    browser = find_browser_executable()
    if browser:
        puppeteer_cfg["executablePath"] = browser
    puppeteer_cfg_path = work_dir / "puppeteer-config.json"
    puppeteer_cfg_path.write_text(json.dumps(puppeteer_cfg), encoding="utf-8")

    mermaid_cfg = {
        "theme": "neutral",
        "flowchart": {
            "useMaxWidth": False,
            "htmlLabels": True,
            "curve": "basis",
            "padding": 14,
            "wrappingWidth": 280,
        },
        "themeVariables": {
            "fontFamily": "DejaVu Sans, Arial, Helvetica, sans-serif",
            "fontSize": "14px",
        },
    }
    mermaid_cfg_path = work_dir / "mermaid-config.json"
    mermaid_cfg_path.write_text(json.dumps(mermaid_cfg), encoding="utf-8")
    return puppeteer_cfg_path, mermaid_cfg_path


def render_mermaid_blocks(content: str, work_dir: Path) -> str:
    """Render all ```mermaid blocks into high-DPI PNGs and embed them as centered LaTeX figures."""
    if not MERMAID_BLOCK_RE.search(content):
        return content

    mmdc = shutil.which("mmdc")
    if not mmdc:
        print("Warning: 'mmdc' (mermaid-cli) not found; leaving mermaid blocks as code.")
        return content

    puppeteer_cfg_path, mermaid_cfg_path = create_mermaid_configs(work_dir)
    counter = 0

    def _replace(match: re.Match) -> str:
        nonlocal counter
        indent = match.group(1)
        diagram_src = match.group(2).strip() + "\n"
        counter += 1
        mmd_path = work_dir / f"diagram_{counter}.mmd"
        png_path = work_dir / f"diagram_{counter}.png"
        mmd_path.write_text(diagram_src, encoding="utf-8")

        cmd = [
            mmdc,
            "-i", str(mmd_path),
            "-o", str(png_path),
            "-s", str(MERMAID_SCALE),
            "-b", "white",
            "-p", str(puppeteer_cfg_path),
            "-c", str(mermaid_cfg_path),
        ]
        subprocess.run(cmd, check=True)

        # Compute natural width in inches (CSS px / 96) capped at page text width
        width_opt = r"width=\linewidth"
        dims = read_png_dimensions(png_path)
        if dims:
            px_w, _ = dims
            natural_in = (px_w / MERMAID_SCALE) / 96.0
            target_in = min(natural_in, MAX_DIAGRAM_WIDTH_IN)
            width_opt = f"width={target_in:.2f}in"

        # Use an indivisible centered box so diagrams never split across pages or float away
        img_posix = png_path.resolve().as_posix()
        latex_block = (
            f"{indent}\\begin{{center}}\n"
            f"{indent}\\includegraphics[{width_opt},height=0.48\\textheight,keepaspectratio]{{{img_posix}}}\n"
            f"{indent}\\end{{center}}"
        )
        return latex_block

    return MERMAID_BLOCK_RE.sub(_replace, content)


def convert_md_to_pdf():
    # Files to convert: filename -> subtitle shown as "author" on title page
    FILES = {
        "Compiled Notes.md": "Compiled Revision Notes",
        "Lab Notes.md":      "Lab Notes",
    }

    # 1. Create the header file
    with open("header.tex", "w", encoding="utf-8") as f:
        f.write(LATEX_HEADER)

    for filename, subtitle in FILES.items():
        for path in Path(".").rglob(filename):
            course_name = path.parent.name
            output_path = path.with_suffix(".pdf")
            temp_md_path = path.with_name("temp_compiled.md")
            mermaid_dir = Path(tempfile.mkdtemp(prefix="mermaid_"))

            print(f"Converting: {path} for Course: {course_name} ({subtitle})")

            try:
                # 2. Render any Mermaid blocks to PNGs and prepend page break after TOC
                with open(path, "r", encoding="utf-8") as original:
                    content = original.read()

                content = render_mermaid_blocks(content, mermaid_dir)

                with open(temp_md_path, "w", encoding="utf-8") as temp_file:
                    temp_file.write("\\newpage\n\n" + content)

                # 3. Construct Pandoc command using the temp file
                cmd = [
                    "pandoc", str(temp_md_path),
                    "-o", str(output_path),
                    "--pdf-engine=xelatex",
                    "--include-in-header=header.tex",
                    "--variable", f"title={course_name}",
                    "--variable", f"author={subtitle}",
                    "--variable", "geometry:margin=1in",
                    "--variable", "fontsize=11pt",
                    "--toc",
                    "--toc-depth=2",
                    "--variable", "toc-title=Table of Contents",
                    "-V", "colorlinks=true",
                    "-V", "linkcolor=blue",
                    "-V", "urlcolor=blue",
                ]

                subprocess.run(cmd, check=True)
                print(f"Successfully created {output_path}")
            except subprocess.CalledProcessError as e:
                print(f"Error converting {path}: {e}")
            finally:
                # 4. Cleanup temporary files and rendered diagram images
                if os.path.exists(temp_md_path):
                    os.remove(temp_md_path)
                shutil.rmtree(mermaid_dir, ignore_errors=True)

    # Cleanup header
    if os.path.exists("header.tex"):
        os.remove("header.tex")


if __name__ == "__main__":
    convert_md_to_pdf()
