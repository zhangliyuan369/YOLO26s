"""Build a review copy of manuscript.md with XeLaTeX, ReportLab and PyMuPDF.

Requires TeX Live with fontspec, booktabs, xcolor and hyperref, the Liberation
Serif and Noto Sans fonts, Python 3.10+, reportlab and pymupdf. Run only on
trusted project sources. The layout checks are specific to the eight-page draft.
"""
import argparse
import io
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import tempfile

import fitz
from reportlab.pdfgen.canvas import Canvas


ROOT = Path(__file__).resolve().parent
TREE = "https://github.com/zhangliyuan369/YOLO26s/blob/4b2c870be02ab02485958ca65e6a33a4b9e63515/"
REL = "YOLO26_nearfield_dataset/training/dense_v12"
SECTIONS = ["Introduction", "Coherent fitting and projection", "Count decisions",
            "Numerical image formation", "First decision", "Transfer to disk images",
            "Image conditions and timing", "Discussion and references"]
PRE = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[left=23mm,right=23mm,top=20mm,bottom=20mm]{geometry}
\usepackage{amsmath,amssymb,graphicx,fontspec,booktabs}
\usepackage[table]{xcolor}
\usepackage{hyperref}
\setmainfont{Liberation Serif}
\setsansfont{Noto Sans}
\definecolor{navy}{HTML}{16354B}
\definecolor{ink}{HTML}{1E2C34}
\definecolor{teal}{HTML}{006D67}
\definecolor{shade}{HTML}{E4F3F1}
\hypersetup{colorlinks=true,urlcolor=teal,linkcolor=teal}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\emergencystretch}{2em}
\newcommand{\major}[1]{\par\addvspace{9pt}{\sffamily\bfseries\color{navy}\fontsize{14}{17}\selectfont #1\par}\nopagebreak}
\newcommand{\minor}[1]{\par\addvspace{8pt}{\sffamily\bfseries\color{teal}\fontsize{11.1}{14}\selectfont #1\par}\nopagebreak}
\newcommand{\bodyfont}[2]{\fontsize{#1}{#2}\selectfont
\setlength{\abovedisplayskip}{5pt}\setlength{\belowdisplayskip}{5pt}
\setlength{\abovedisplayshortskip}{3pt}\setlength{\belowdisplayshortskip}{4pt}}
\begin{document}
\color{ink}
"""
SIZES = [(11.6,15.1),(10.7,13.25),(11.4,15.2),(11.8,16.2),
         (10.5,12.9),(11,14.2),(11,14.2),(11.6,15.2)]


def inline(s):
    def link(m):
        title, url = m.groups()
        if title == "DOI":
            title = "doi " + url.removeprefix("https://doi.org/")
        if not url.startswith("https://"):
            url = TREE + posixpath.normpath(posixpath.join(REL, url))
        return r"\href{" + url + "}{" + title + "}"
    s = s.replace("%", r"\%").replace("&", r"\&")
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"\*([^*]+)\*", r"\\textit{\1}", s)
    return s


def table(block, i):
    rows = [[c.strip() for c in r.strip("|").split("|")] for r in block.splitlines()]
    titles = ["First decision in experiment A", "Rechecking rejected pairs in experiment B",
              "Auxiliary methods and the network removal control"]
    heads = [
        ["Condition","Pairs / singles","Gain","Projection","Difference in points [95\\% interval]"],
        ["Reconsideration rule","Complete pairs / 1,152","Complete singles / 576","Splits / 576"],
        ["Processing route","Complete singles / 576","Splits / 576","Complete pairs / 1,152"]]
    labels = ["Standard","Gain × projection, post-refit","Learned restoration with full verification"]
    data = [heads[i]] + rows[2:]
    spec = "l"+"r"*(len(heads[i])-1)
    lines = [r"{\sffamily\fontsize{9}{11}\selectfont\color{navy}\textbf{Table "+
             str(i+1)+".} "+titles[i]+r"\par}",
             r"{\sffamily\fontsize{8.4}{10.5}\selectfont\arrayrulecolor{teal}",
             r"\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.26}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+spec+r"@{}}\toprule"]
    for n, row in enumerate(data):
        if len(row) != len(heads[i]):
            raise ValueError(row)
        if row[0] == labels[i]:
            row = [r"\textcolor{teal}{\textbf{"+c+"}}" for c in row]
        lines.append(" & ".join(row).replace("−", "$-$")+r"\\")
        if n == 0:
            lines.append(r"\midrule")
    lines.append(r"\bottomrule\end{tabular*}\par}\vspace{2pt}")
    return "\n".join(lines)


def latex(md):
    parts = [PRE]
    tables = 0
    page = 0
    breaks = ("# Verifying", "## 2. Methods", "### 2.3.", "### 2.5.", "## 3. Results",
              "### 3.3.", "![Paired interior", "## 4. Discussion")
    for s in md.strip().split("\n\n"):
        if s.startswith(breaks):
            if not s.startswith(breaks[page]):
                raise ValueError("Unexpected section order")
            if page:
                parts.append(r"\clearpage")
            parts.append(r"\bodyfont{%s}{%s}" % SIZES[page])
            page += 1
        if s.startswith("# "):
            parts.append(r"{\bfseries\color{navy}\fontsize{24}{27}\selectfont\raggedright "
                         +inline(s[2:])+r"\par}")
        elif s.startswith("Working manuscript"):
            parts.append(r"{\color{teal}\sffamily\small "+inline(s)+r"\par}\vspace{3pt}")
        elif s.startswith("## "):
            parts.append(r"\major{"+inline(s[3:])+"}")
        elif s.startswith("### "):
            parts.append(r"\minor{"+inline(s[4:])+"}")
        elif s.startswith("$$"):
            parts.append(r"\begin{equation}"+s[2:-2].strip()+r"\end{equation}")
        elif s.startswith("!["):
            file = s.split("](")[1][:-1]
            width = {5:".695", 6:".92", 7:".94"}[page]
            parts.append(r"{\centering\includegraphics[width="+width+r"\linewidth]{"+file+r"}\par}")
        elif s.startswith("**Figure"):
            parts.append(r"{\sffamily\color{navy}\fontsize{9}{12}\selectfont "+inline(s)+r"\par}")
        elif s.startswith("|"):
            parts.append(table(s,tables))
            tables += 1
        elif s.startswith("1. Z. Li"):
            parts.append(r"{\fontsize{10.5}{13.2}\selectfont")
            for ref in s.splitlines():
                parts.append(r"\hangindent=13pt\hangafter=1 "+inline(ref)+r"\par")
            parts.append("}")
        else:
            parts.append(inline(s)+r"\par")
    if page != 8 or tables != 3:
        raise ValueError("Unexpected page or table count")
    return "\n".join(parts+[r"\end{document}"])


def furniture(w, h):
    buf = io.BytesIO()
    out = Canvas(buf, pagesize=(w,h), invariant=True)
    margin = 65.2
    for n, label in enumerate(SECTIONS, 1):
        out.setStrokeColorRGB(.73,.8,.82)
        out.setLineWidth(.55)
        for y in (h-43,43):
            out.line(margin,y,w-margin,y)
        out.setFillColorRGB(.0,.41,.38)
        out.setFont("Helvetica-Bold",8.5)
        out.drawString(margin,h-34,"COMPUTATIONAL OPTICS")
        out.setFillColorRGB(.18,.3,.37)
        out.setFont("Helvetica",9)
        out.drawRightString(w-margin,h-34,label)
        out.setFont("Helvetica",8.5)
        out.drawString(margin,28,"Single-source tangent projection     /     Numerical study")
        out.setFont("Helvetica-Bold",8.5)
        out.drawRightString(w-margin,28,f"{n}   /   {len(SECTIONS)}")
        out.showPage()
    out.save()
    return fitz.open(stream=buf.getvalue(),filetype="pdf")


def build(out):
    md = (ROOT/"manuscript.md").read_text(encoding="utf8")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp/"results").mkdir()
        for f in ("projection.png","outcomes.png","example.png"):
            shutil.copyfile(ROOT/"results"/f,tmp/"results"/f)
        (tmp/"paper.tex").write_text(latex(md),encoding="utf8")
        result = subprocess.run(["xelatex","-interaction=nonstopmode","-halt-on-error",
                                 "-no-shell-escape","paper.tex"],cwd=tmp,stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,encoding="utf8")
        if result.returncode:
            raise RuntimeError(result.stdout[-1800:])
        with fitz.open(tmp/"paper.pdf") as doc:
            for p in doc:
                print(p.number+1,round(max(b[3] for b in p.get_text("blocks"))),p.get_text()[:45])
            warnings = [l for l in result.stdout.splitlines()
                        if "Overfull" in l or "Missing character" in l]
            if len(doc) != 8 or warnings:
                raise ValueError((len(doc),warnings))
            doc.set_metadata(dict(title=md.splitlines()[0][2:],subject="Numerical study, review copy"))
            doc.set_toc([[1,s,n] for n,s in enumerate(SECTIONS,1)])
            with furniture(doc[0].rect.width,doc[0].rect.height) as marks:
                for n,p in enumerate(doc):
                    p.show_pdf_page(p.rect,marks,n)
            doc.save(out,garbage=4,deflate=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new PDF path")
    build(args.output)
