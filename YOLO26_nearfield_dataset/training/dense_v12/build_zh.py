"""Editable Chinese manuscript. Requires pandoc, python-docx, Noto CJK fonts and soffice."""
import argparse
import re
from pathlib import Path
import subprocess
import tempfile

from docx import Document
from docx.shared import Mm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align

ROOT = Path(__file__).resolve().parent
NAME = 'Fresnel_Rings_ZH_R2'
SONG, HEI = 'Noto Serif CJK SC', 'Noto Sans CJK SC'
NAVY, GRAY = '152A38', '303E45'


def tag(parent, name, **attrs):
    e = OxmlElement('w:'+name)
    for k,v in attrs.items():
        e.set(qn('w:'+k),str(v))
    parent.append(e)
    return e


def font(x, size, family=SONG, color='141C22', bold=None):
    x.font.name='Times New Roman'
    x.font.size=Pt(size)
    x.font.color.rgb=RGBColor.from_string(color)
    if bold is not None:
        x.font.bold=bold
    f=x._element.get_or_add_rPr().rFonts
    for key in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
        f.attrib.pop(qn('w:'+key),None)
    f.set(qn('w:eastAsia'),family)


def build(out):
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/'source.docx'
        md=(ROOT/'manuscript_zh.md').read_text(encoding='utf-8')
        subprocess.run(['pandoc','-f','markdown+tex_math_dollars','-o',src],cwd=ROOT,check=True,
                       input=md.replace('<!-- page -->','PAGESEPARATOR').encode('utf-8'))
        doc=Document(src)
    sec=doc.sections[0]
    sec.page_height,sec.page_width=Mm(297),Mm(210)
    sec.top_margin,sec.bottom_margin=Mm(21),Mm(19)
    sec.left_margin=sec.right_margin=Mm(23)
    sec.header_distance=sec.footer_distance=Mm(10)
    for name in ['Normal','First Paragraph','Body Text','Heading 1','Heading 2','Heading 3']:
        font(next(st for st in doc.styles if st.name==name),11)
    p=sec.header.paragraphs[0]
    p.alignment=Align.RIGHT
    font(p.add_run('单环切空间投影与重叠衍射环判别'),8.5,HEI,GRAY)
    p=sec.footer.paragraphs[0]
    p.alignment=Align.CENTER

    tag(p._p,'fldSimple',instr='PAGE')
    for sh,w in zip(doc.inline_shapes,[149,118,147,139,147],strict=True):
        h=sh.height/sh.width
        sh.width=Mm(w)
        sh.height=Mm(w*h)
    new_page=False
    page=0
    for i,p in enumerate(doc.paragraphs):
        s=p.text
        fmt=p.paragraph_format
        if s=='PAGESEPARATOR':
            p._p.getparent().remove(p._p)
            new_page=True
            continue
        if new_page:
            new_page=False
            fmt.page_break_before=True
            page+=1
        size=[11.5,10.7,10.6,10.6,10.6,10.6,10.5,10.5,10.5,10.7][page]
        family,color,bold=SONG,'141C22',None
        before,after,spacing=0,5,[1.18,1.11,1.07,1.07,1.05,1.07,1.08,1.06,1.045,1.085][page]
        fmt.first_line_indent=Pt(0)
        fmt.widow_control=True
        p.alignment=Align.JUSTIFY
        if p.style.name.startswith('Heading'):
            size=[18,14.5,12][int(p.style.name[-1])-1]
            family,color,bold=HEI,NAVY,True
            before=0 if fmt.page_break_before or not i else 5
            after=9 if not i else 5
            spacing=1.08
            p.alignment=Align.CENTER if not i else Align.LEFT
            fmt.keep_with_next=True
        elif p._p.xpath('.//w:drawing'):
            p.alignment=Align.CENTER
            fmt.keep_with_next=True
            after,spacing=3,1.0
        elif p._p.xpath('.//m:oMathPara'):
            p.alignment=Align.CENTER
            after,spacing=4,1.0
        elif re.match(r'^[图表] [AB]?\d+　',s):
            size,family,color=9.2,HEI,GRAY
            spacing=1.02
            after=5
            fmt.keep_with_next=s.startswith('表 ')
        elif s.startswith('['):
            size=9.3
            fmt.left_indent=Pt(13)
            fmt.first_line_indent=Pt(-13)
            spacing=1.01
            after=3
            p.alignment=Align.LEFT
        elif s.startswith('关键词'):
            size,family,color=10,HEI,GRAY
        elif s.startswith('摘要'):
            size=11
        else:
            fmt.first_line_indent=Pt(2*size)
        fmt.space_before=Pt(before)
        fmt.space_after=Pt(after)
        fmt.line_spacing=spacing
        for r in p.runs:
            font(r,size,family,color,bold)
    assert page==9
    for n,t in enumerate(doc.tables):
        widths=[[67,25,17,55],[68,30,39,27],[36,26,26,76],[35,33,20,20,56],[56,40,41,27],[63,36,26,39]][n]
        t.autofit=False
        t.style=None
        borders=tag(t._tbl.tblPr,'tblBorders')
        for side in ('top','bottom','insideH'):
            tag(borders,side,val='single',sz=5 if side!='insideH' else 3,color='95A8B3' if side!='insideH' else 'D9E1E4')
        for j,col in enumerate(t.columns):
            col.width=Mm(widths[j])
        for k,row in enumerate(t.rows):
            tr=row._tr.get_or_add_trPr()
            tag(tr,'cantSplit')
            if not k:
                tag(tr,'tblHeader')
            for j,c in enumerate(row.cells):
                c.width=Mm(widths[j])
                tag(c._tc.get_or_add_tcPr(),'shd',fill='ECF1F3' if not k else 'FFFFFF')
                for p in c.paragraphs:
                    p.alignment=Align.RIGHT if j else Align.LEFT
                    fmt=p.paragraph_format
                    fmt.first_line_indent=Pt(0)
                    fmt.space_before=fmt.space_after=Pt(1.7)
                    fmt.line_spacing=1.02
                    for r in p.runs:
                        font(r,9.3,HEI,NAVY,not k)
    doc.core_properties.title=doc.paragraphs[0].text
    doc.core_properties.author=''
    doc.core_properties.subject='相干衍射数值研究'
    doc.save(out/(NAME+'.docx'))
    with tempfile.TemporaryDirectory() as user:
        subprocess.run(['soffice','-env:UserInstallation='+Path(user).as_uri(),
                        '--headless','--convert-to','pdf','--outdir',out,out/(NAME+'.docx')],check=True)
    if not (out/(NAME+'.pdf')).exists():
        raise RuntimeError('PDF conversion failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    target=parser.parse_args().out.resolve()
    target.mkdir(parents=True,exist_ok=False)
    build(target)
