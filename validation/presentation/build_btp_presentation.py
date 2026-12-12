from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "BTP_10_Minute_After_Midsem_Presentation_Expanded.pptx"
GUIDE_OUT = ROOT / "BTP_10_Minute_After_Midsem_Presentation_Notes.md"
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]

BG = "0B1220"
PANEL = "121D30"
PANEL2 = "17253A"
WHITE = "F4F7FB"
MUTED = "A8B6C8"
FAINT = "708198"
CYAN = "39D0C8"
BLUE = "52A9FF"
AMBER = "FFC857"
CORAL = "FF7C78"
GREEN = "65D98B"
LINE = "28384E"
FONT = "Aptos"


def rgb(value):
    return RGBColor.from_string(value)


def shape(slide, kind, x, y, w, h, fill, line=None, radius=None):
    sh = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    else:
        sh.fill.background()
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(1)
    else:
        sh.line.fill.background()
    return sh


def box(slide, x, y, w, h, fill=PANEL, line=None):
    return shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill, line)


def text(slide, value, x, y, w, h, size=16, color=WHITE, bold=False,
         align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, margin=0.04,
         font=FONT, italic=False):
    value = value.replace("`", "")
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.clear()
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_after = Pt(0)
    run = p.add_run()
    run.text = value
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = rgb(color)
    return tb


def line(slide, x1, y1, x2, y2, color=LINE, width=1.2, dash=None):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                    Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = rgb(color)
    ln.line.width = Pt(width)
    if dash:
        ln.line.dash_style = dash
    return ln


def pill(slide, label, x, y, w, color=CYAN, bg=PANEL2, size=10):
    box(slide, x, y, w, 0.31, bg)
    text(slide, label, x + .06, y + .015, w - .12, .27, size, color, True,
         PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, 0)


def bullet(slide, label, x, y, w, size=15, color=WHITE, dot=CYAN, h=.43):
    shape(slide, MSO_SHAPE.OVAL, x, y + .11, .09, .09, dot)
    text(slide, label, x + .2, y, w - .2, h, size, color, False, margin=0)


def notes(slide, value):
    slide.notes_slide.notes_text_frame.text = value


def base(section, title, duration, n, subtitle=None):
    s = prs.slides.add_slide(blank)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    # Header rail and section label
    shape(s, MSO_SHAPE.RECTANGLE, 0, 0, 13.333, .055, CYAN)
    text(s, section.upper(), .52, .24, 8, .25, 10, CYAN, True, margin=0)
    text(s, title, .52, .61, 11.2, .59, 27, WHITE, True, margin=0)
    if subtitle:
        text(s, subtitle, .55, 1.22, 11.8, .35, 12, MUTED, False, margin=0)
    pill(s, duration, 11.83, .28, .95, CYAN, PANEL2, 10)
    line(s, .52, 7.05, 12.82, 7.05, LINE, .8)
    text(s, "BTP  •  SOFA + CUDA", .55, 7.12, 4.5, .19, 9, FAINT, True, margin=0)
    text(s, f"{n:02d} / 12", 11.72, 7.10, 1.08, .22, 9, FAINT, True,
         PP_ALIGN.RIGHT, margin=0)
    return s


def card(slide, x, y, w, h, heading, body=None, accent=CYAN,
         head_size=15, body_size=12.5):
    box(slide, x, y, w, h, PANEL, LINE)
    shape(slide, MSO_SHAPE.RECTANGLE, x, y, .055, h, accent)
    text(slide, heading, x + .18, y + .15, w - .34, .34,
         head_size, accent, True, margin=0)
    if body:
        text(slide, body, x + .18, y + .57, w - .34, h - .68,
             body_size, WHITE, False, margin=0)


def set_cell_text(cell, val, size, color, bold=False, align=PP_ALIGN.LEFT):
    cell.text = val
    cell.margin_left = Inches(.08)
    cell.margin_right = Inches(.06)
    cell.margin_top = Inches(.045)
    cell.margin_bottom = Inches(.03)
    for p in cell.text_frame.paragraphs:
        p.alignment = align
        for r in p.runs:
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = rgb(color)


# 1 — Cover
s = prs.slides.add_slide(blank)
s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(BG)
shape(s, MSO_SHAPE.RECTANGLE, 0, 0, .12, 7.5, CYAN)
text(s, "BACHELOR OF TECHNOLOGY PROJECT  •  AFTER-MID-SEM REVIEW",
     .72, .54, 10.5, .27, 10, CYAN, True, margin=0)
text(s, "GPU integration for\ndeformable tissue simulation",
     .72, 1.03, 7.9, 1.46, 33, WHITE, True, margin=0)
text(s, "Connecting CUDA FEM, GPU collision/contact, and tearing in SOFA",
     .75, 2.67, 7.6, .45, 16, MUTED, False, margin=0)
# Flow motif
flow_x = [8.95, 10.02, 11.10, 12.13]
flow_labels = [("DETECT", CYAN), ("CONTACT", AMBER), ("FEM", BLUE), ("TEAR", CORAL)]
for i, (label, col) in enumerate(flow_labels):
    box(s, flow_x[i], 1.28, .88, .75, PANEL2, col)
    text(s, label, flow_x[i] + .04, 1.50, .80, .28, 11, col, True,
         PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, 0)
    if i < 3:
        line(s, flow_x[i] + .90, 1.66, flow_x[i+1] - .04, 1.66, FAINT, 1.4)
        shape(s, MSO_SHAPE.CHEVRON, flow_x[i+1] - .10, 1.56, .16, .20, FAINT)
box(s, .72, 3.52, 11.95, 2.62, PANEL)
text(s, "PROJECT DETAILS", .98, 3.78, 3, .3, 11, CYAN, True, margin=0)
text(s, "Course / code", .98, 4.26, 1.65, .27, 11, MUTED, True, margin=0)
text(s, "BTP • COD492", 2.63, 4.24, 3.55, .32, 13, WHITE, False, margin=0)
text(s, "Student", .98, 4.77, 1.65, .27, 11, MUTED, True, margin=0)
text(s, "Sankalp Omkar • 2023CS10639", 2.63, 4.75, 3.55, .32, 13, WHITE, False, margin=0)
text(s, "Faculty supervisor", 6.60, 4.26, 1.65, .27, 11, MUTED, True, margin=0)
text(s, "Prof. Rahul Narain", 8.40, 4.24, 3.68, .32, 13, WHITE, False, margin=0)
text(s, "Technical collaborators", 6.60, 4.77, 1.72, .29, 11, MUTED, True, margin=0)
text(s, "Purushottam • Arfin • Akshit", 8.40, 4.75, 3.8, .32, 13, WHITE, False, margin=0)
line(s, .98, 5.38, 12.35, 5.38, LINE, .8)
text(s, "Scope: project brief §1.1 — GPU-based simulation integration",
     .98, 5.60, 7.8, .31, 12, MUTED, False, margin=0)
text(s, "10-minute presentation", 10.20, 6.75, 2.48, .25, 10, FAINT, True,
     PP_ALIGN.RIGHT, margin=0)
notes(s, "Opening: This is my post-mid-sem update on project section 1.1, GPU-based simulation. "
      "Before mid-sem I had mainly read Purushottam's code; after mid-sem I worked on integrating the FEM, collision/contact, and tearing paths. "
      "Before presenting, replace the bracketed course, student, and faculty-supervisor fields with the official details.")

# 2 — Problem
s = base("Problem statement", "Separate GPU components were not yet one simulation path",
         "0:50", 2, "The project target is a real-time deformation-and-tearing loop for virtual tissue in SOFA.")
card(s, .58, 1.83, 5.92, 3.90, "STARTING BOTTLENECK",
     "SOFA schedules most of the simulation on the CPU.\n\n"
     "GPU FEM and GPU collision existed as separate student components.\n\n"
     "Moving mesh/contact data CPU → GPU → CPU between isolated stages can erase the benefit.",
     CORAL, 14, 16)
card(s, 6.78, 1.83, 5.96, 3.90, "INTEGRATION GOAL",
     "Connect elastic forces, tool–tissue collision, contact loading, state update, and tearing inside one SOFA timestep.\n\n"
     "Keep bulk mesh and contact data on the GPU where the path supports it.\n\n"
     "Long-term target: physically plausible simulation at ≥60 FPS on representative tissue.",
     CYAN, 14, 16)
box(s, .58, 5.98, 12.16, .62, PANEL2)
text(s, "60 FPS is a project objective — it has not been established on a representative interactive workload.",
     .82, 6.12, 11.7, .30, 13, AMBER, True, PP_ALIGN.CENTER, margin=0)
notes(s, "The key problem was integration, not inventing a new FEM or broad-phase algorithm. "
      "Two CUDA components had been tested separately, but the simulation needed a producer-to-consumer path with fewer bulk transfers. "
      "The 60 FPS goal remains an objective, not a result demonstrated by these synthetic scenes.")

# 3 — Mid-sem status
s = base("Mid-sem status", "At mid-sem: code reading, integration still ahead",
         "0:50", 3, "My implementation work started after the mid-sem review.")
box(s, .60, 1.82, 3.05, 4.62, PANEL2)
pill(s, "BEFORE MID-SEM", .86, 2.10, 1.55, BLUE, PANEL, 9)
text(s, "I had mainly read\nPurushottam's code", .86, 2.68, 2.48, .95, 22, WHITE, True, margin=0)
text(s, "No combined GPU pipeline had been integrated by me yet.",
     .86, 4.03, 2.45, .87, 13, MUTED, False, margin=0)
line(s, 3.84, 4.08, 4.36, 4.08, CYAN, 2)
shape(s, MSO_SHAPE.CHEVRON, 4.23, 3.95, .25, .25, CYAN)
card(s, 4.72, 1.82, 2.48, 4.62, "PURUSHOTTAM",
     "CUDA triangular FEM\n\n`addForce()`\ninternal elastic forces\n\n`addDForce()`\nsolver tangent", BLUE, 13, 13)
card(s, 7.43, 1.82, 2.48, 4.62, "ARFIN",
     "GPU collision detection\n\nbroad phase\nmodel-pair candidates\n\nnarrow phase\nfeature contacts", CYAN, 13, 13)
card(s, 10.14, 1.82, 2.58, 4.62, "AKSHIT",
     "Separate tearing plugin\n\nstress-driven crack selection\n\nmesh split / incise\n\nneeded SOFA + CUDA integration", CORAL, 13, 13)
notes(s, "At mid-sem, I had not yet done the integration. I had read Purushottam's FEM implementation. "
      "Arfin's GPU collision detection and Akshit's tearing plugin were separate contributions that had to be connected to the same tissue state and SOFA timestep.")

# 4 — One timestep
s = base("After mid-sem • integration", "One SOFA timestep links detection, deformation, and tearing",
         "0:50", 4, "CPU orchestration remains; CUDA executes the bulk geometry, force, and vector work in the configured path.")
# Two swim lanes
text(s, "SOFA / HOST", .60, 1.77, 1.22, .24, 10, AMBER, True, margin=0)
box(s, .58, 2.08, 12.18, .88, "1B2432")
for x, label, w in [(0.83,"Animation loop + tool pose",2.16),
                    (3.25,"Model-pair dispatch",1.90),
                    (7.92,"Implicit solver / CG control",2.25),
                    (10.70,"Tear topology commit",1.82)]:
    box(s, x, 2.30, w, .42, PANEL2, AMBER)
    text(s, label, x+.07, 2.37, w-.14, .24, 10.5, WHITE, True,
         PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, 0)
text(s, "CUDA / DEVICE", .60, 3.25, 1.30, .24, 10, CYAN, True, margin=0)
box(s, .58, 3.57, 12.18, 1.56, "101D2E")
gpus = [(0.80,"AABB",1.20),(2.24,"Broad phase",1.55),(4.65,"Narrow phase",1.55),
        (6.70,"Penalty + FEM",1.82),(8.78,"CG vector kernels",1.80),(10.84,"Tear kernels",1.75)]
for i,(x,label,w) in enumerate(gpus):
    box(s,x,3.98,w,.65,PANEL2,CYAN if i<3 else (AMBER if i<5 else CORAL))
    col = CYAN if i<3 else (AMBER if i<5 else CORAL)
    text(s,label,x+.07,4.18,w-.14,.24,11,col,True,PP_ALIGN.CENTER,MSO_ANCHOR.MIDDLE,0)
    if i < len(gpus)-1:
        nx,nlabel,nw=gpus[i+1]
        line(s,x+w+.02,4.30,nx-.07,4.30,FAINT,1.2)
        shape(s,MSO_SHAPE.CHEVRON,nx-.13,4.20,.16,.20,FAINT)
# Host crossings / outputs
line(s, 4.20, 2.96, 4.20, 3.74, AMBER, 1.2)
text(s, "pair IDs to host", 4.30, 3.18, 1.46, .22, 9.2, AMBER, True, margin=0)
line(s, 11.62, 2.96, 11.62, 3.74, CORAL, 1.2)
text(s, "mesh update to host", 9.70, 3.18, 1.78, .22, 9.2, CORAL, True,
     align=PP_ALIGN.RIGHT, margin=0)
box(s, .60, 5.62, 12.18, .86, PANEL)
text(s, "GPU global memory", .84, 5.82, 1.72, .25, 11, CYAN, True, margin=0)
text(s, "positions • velocities • forces • contact records • FEM stress / tear workspace",
     2.55, 5.80, 9.85, .28, 11.5, WHITE, False, margin=0)
text(s, "CPU keeps SOFA graph, solver control, model-pair pointers, and topology objects.",
     .82, 6.63, 11.8, .25, 11, MUTED, False, margin=0)
notes(s, "Walk left to right. SOFA's animation loop and solver still run on the host. "
      "GPU broad phase computes bounds and compacts candidate model pairs; those compact pair indices return to SOFA for dispatch. "
      "The narrow phase writes feature contacts to device storage. During the solver force pass, the CUDA penalty field and CUDA FEM contribute forces, and CUDA vector kernels update state. "
      "Tearing reads stress and performs device stages, but the SOFA topology edit is a host-side commit that can trigger rebuilds and transfers. This is a hybrid pipeline, not one monolithic GPU kernel or zero-transfer loop.")

# 5 — Qualitative control-flow evidence
s = base("Qualitative integration evidence", "CPU and GPU have separate jobs at each phase",
         "0:45", 5, "The same SOFA timestep dispatches between host control and CUDA computation.")
text(s, "PHASE", .82, 1.81, 1.30, .24, 10, CYAN, True, margin=0)
text(s, "CPU / HOST RESPONSIBILITY", 2.34, 1.81, 4.10, .24, 10, AMBER, True, margin=0)
text(s, "GPU / DEVICE RESPONSIBILITY", 6.78, 1.81, 5.50, .24, 10, CYAN, True, margin=0)
phase_rows = [
    ("BROAD PHASE", "SOFA collects collision-model pointers and dispatches candidate model pairs.",
     "Reads device positions; computes AABBs and compacts candidate pairs. Pair IDs return to host for SOFA dispatch.", CYAN),
    ("NARROW PHASE", "Queues the selected SOFA model pairs; topology and component links remain host-managed.",
     "Uses indexed triangles and device positions to build candidates and feature contacts; detailed contact payload stays device-side.", CYAN),
    ("CONTACT + FEM", "The implicit solver starts force assembly and controls its CG iterations.",
     "Penalty contact and FEM addForce/addDForce kernels accumulate force/tangent terms; CUDA vector kernels support the solve.", AMBER),
    ("TEARING", "SOFA owns topology edits, mappings, and rebuilds after connectivity changes.",
     "CUDA processes stress/selection/split buffers; crack walk is sequential. Path/topology data sync to host for commit.", CORAL),
]
for i, (phase, host, device, accent) in enumerate(phase_rows):
    y = 2.14 + i * .96
    box(s, .60, y, 12.13, .84, PANEL, LINE)
    shape(s, MSO_SHAPE.RECTANGLE, .60, y, .055, .84, accent)
    text(s, phase, .82, y + .15, 1.36, .48, 10, accent, True, margin=0)
    text(s, host, 2.34, y + .10, 4.12, .63, 10.5, WHITE, False, margin=0)
    line(s, 6.59, y + .13, 6.59, y + .70, LINE, .8)
    text(s, device, 6.78, y + .10, 5.62, .63, 10.5, WHITE, False, margin=0)
box(s, .60, 6.12, 12.13, .48, PANEL2)
text(s, "Integration evidence: each phase consumes the preceding phase's state/results in one run; CPU orchestration remains part of the path.",
     .84, 6.25, 11.63, .22, 10.5, GREEN, True, PP_ALIGN.CENTER, margin=0)

# 6 — GPU memory residency and measured transfers
s = base("Data residency and transfers", "CUDA phases reuse device-resident arrays",
         "0:45", 6, "Direct device-pointer access avoids deliberate full-mesh staging between the configured CUDA phases.")
card(s, .60, 1.84, 5.94, 2.02, "GPU GLOBAL MEMORY • BULK ARRAYS",
     "CudaVec3f positions, velocities, and force vectors\nCollision workspaces and detailed contact records\nFEM stress and tearing work buffers\nCUDA paths use deviceRead() / deviceWrite() pointers.",
     CYAN, 12.5, 12.2)
card(s, 6.78, 1.84, 5.94, 2.02, "CPU RAM • CONTROL / TOPOLOGY",
     "SOFA graph, model pointers, solver control, topology, and configuration\nSource-level crossings include pair IDs for host dispatch and topology/path updates after tearing; dependent buffers can be rebuilt.",
     AMBER, 12.5, 12.2)
box(s, .60, 4.02, 12.12, .55, PANEL2)
text(s, "KERNEL SCRATCH", .82, 4.18, 1.52, .22, 10, BLUE, True, margin=0)
text(s, "AABB reduction uses block shared memory; registers/local memory hold per-thread temporary values. These are scratch, not the tissue mesh.",
     2.45, 4.16, 9.98, .25, 10.5, WHITE, False, margin=0)
text(s, "NSIGHT SYSTEMS • COMBINED 150-STEP SCENE • RUN-WIDE CUDA MEMORY OPERATIONS",
     .82, 4.76, 11.92, .24, 10, CYAN, True, margin=0)
transfer_cards = [
    ("DEVICE → HOST", "33.576 MB", "9,745 calls", CORAL),
    ("HOST → DEVICE", "24.453 MB", "599 calls", BLUE),
    ("DEVICE → DEVICE", "39.875 MB", "464 calls", CYAN),
]
for i, (label, amount, count, accent) in enumerate(transfer_cards):
    x = .60 + i * 4.12
    box(s, x, 5.10, 3.90, .88, PANEL, LINE)
    text(s, label, x + .12, 5.22, 3.66, .20, 9.5, MUTED, True, PP_ALIGN.CENTER, margin=0)
    text(s, amount, x + .12, 5.45, 2.03, .30, 14, accent, True, PP_ALIGN.CENTER, margin=0)
    text(s, count, x + 2.11, 5.48, 1.66, .25, 10.5, WHITE, True, PP_ALIGN.CENTER, margin=0)
text(s, "Includes startup + tear. Nsight does not isolate each copy's payload or time by phase; totals confirm transfers, while their runtime cost remains unmeasured here.",
     .82, 6.17, 11.85, .49, 10.3, AMBER, True, margin=0)

# 7 — Collision/contact/FEM physics
s = base("After mid-sem • force and deformation", "Contact load and tissue elasticity meet in the implicit solve",
         "1:10", 7, "The current response is CUDA penalty contact; Arfin's constraint-based response is a next step.")
card(s, .60, 1.82, 3.85, 2.47, "1  DETECT",
     "Contact record:\nfeature IDs and weights\nnormal and surface gap\n\nGeometry only; no force yet.",
     CYAN, 13, 14)
card(s, 4.74, 1.82, 3.85, 2.47, "2  CONTACT RESPONSE",
     "Penalty:  Fₙ = k · max(0, d꜀ − d)\n\nCUDA addForce() adds equal-and-opposite contact loads to the tissue and tool force vectors.",
     AMBER, 13, 13.2)
card(s, 8.88, 1.82, 3.85, 2.47, "3  FEM ELASTICITY",
     "CUDA FEM addForce() adds internal restoring forces.\n\nStretch → pulls toward rest shape.\nCompression → pushes back apart.",
     BLUE, 13, 13.2)
shape(s, MSO_SHAPE.CHEVRON, 4.44, 2.80, .23, .34, FAINT)
shape(s, MSO_SHAPE.CHEVRON, 8.58, 2.80, .23, .34, FAINT)
box(s, .60, 4.54, 12.13, 1.43, PANEL2)
text(s, "IMPLICIT SOLVER", .86, 4.77, 1.55, .24, 10, CYAN, True, margin=0)
text(s, "f_net = f_contact + f_internal + f_external", .86, 5.16, 4.48, .35,
     15, WHITE, True, margin=0)
line(s, 5.55, 4.77, 5.55, 5.77, LINE, .8)
text(s, "CG uses addDForce(dx) to estimate how force changes for a trial displacement. After the solve, CUDA state kernels update positions and velocities.",
     5.86, 4.92, 6.48, .81, 12, MUTED, False, margin=0)
text(s, "The custom pipeline response hook is empty; the separate CUDA penalty field supplies contact force during solver force assembly.",
     .82, 6.22, 11.65, .50, 10.5, AMBER, True, margin=0)

# 8 — Tearing
s = base("After mid-sem • tearing integration", "Akshit's tearing path now runs with CUDA collision and FEM",
         "0:55", 8, "Tearing consumes the FEM stress and changes the mesh used by later timesteps.")
steps = [
    ("01", "STRESS", "CUDA FEM publishes\ntriangle stress", BLUE),
    ("02", "SELECT", "threshold + K1–K5\nchoose a seed", AMBER),
    ("03", "TRACE", "adjacency-based\ncrack-path walk", CORAL),
    ("04", "SPLIT", "CUDA split / incise\nupdates device state", CYAN),
    ("05", "COMMIT", "SOFA host topology\ncommit + rebuild", GREEN),
]
for i,(num,head,body,col) in enumerate(steps):
    x=.62+i*2.52
    box(s,x,2.14,2.18,2.15,PANEL,LINE)
    text(s,num,x+.16,2.30,.48,.38,22,col,True,margin=0)
    text(s,head,x+.16,2.82,1.85,.30,12,col,True,margin=0)
    text(s,body,x+.16,3.30,1.83,.60,12,WHITE,False,margin=0)
    if i<4:
        line(s,x+2.20,3.17,x+2.45,3.17,FAINT,1.2)
        shape(s,MSO_SHAPE.CHEVRON,x+2.37,3.07,.16,.20,FAINT)
box(s,.62,4.77,5.70,1.25,PANEL2)
text(s,"DEMONSTRATED",.86,4.98,1.50,.26,10,GREEN,True,margin=0)
text(s,"One tear in the combined 150-step scene (frame 43).",
     .86,5.34,5.08,.36,14,WHITE,True,margin=0)
box(s,6.59,4.77,6.12,1.25,PANEL2)
text(s,"STILL BEING FIXED",6.84,4.98,1.75,.26,10,CORAL,True,margin=0)
text(s,"Smooth tear growth, repeatability, and post-tear visual stability.",
     6.84,5.34,5.55,.36,13,WHITE,True,margin=0)
text(s,"Hybrid CPU/GPU update; the crack walk is not massively parallel, and topology is committed through SOFA on the host.",
     .84,6.41,11.80,.30,10.5,MUTED,False,margin=0)
notes(s, "The integrated engine takes the stress produced by the CUDA FEM, applies threshold and K1–K5 selection, follows adjacent triangles to form a crack path, and then splits/incises the mesh. "
      "SOFA topology objects and dependent FEM/visual data are committed or rebuilt on the host, with GPU buffers updated. "
      "The combined synthetic scene demonstrated one tear at frame 43. The audit result is parity for exercised checks, not independent physical ground truth. "
      "The current project still needs fixes for smooth visible tear growth, repeated cuts, and post-tear visual stability. The crack walk itself is a single-thread GPU walk, so do not describe every tearing substage as massively parallel.")

# 9 — Nsight results
s = base("After mid-sem • Nsight evidence", "Nsight observed CUDA kernels from every integrated GPU phase",
         "1:00", 9, "Systems trace: 17 Nov 2026 • 150 batch steps • synthetic 101×71 tissue / 14,000 triangles")
# Table-like rows
tx, ty, tw = .60, 1.83, 7.16
box(s, tx, ty, tw, 4.60, PANEL, LINE)
text(s,"PHASE",tx+.20,ty+.18,1.35,.24,10,CYAN,True,margin=0)
text(s,"OBSERVED CUDA KERNEL INSTANCES",tx+1.78,ty+.18,4.95,.24,10,CYAN,True,margin=0)
rows=[
    ("Broad phase", "AABB 150  •  pair compaction 150", CYAN),
    ("Narrow phase", "candidate generation 134  •  feature proximity 134", CYAN),
    ("Contact response", "penalty force 134  •  dForce 4,523", AMBER),
    ("CUDA FEM", "addForce 150  •  addDForce 4,557", BLUE),
    ("Solver vectors", "vDot / vector operations 8,964", WHITE),
    ("Tearing", "crack walk 2  •  split 2  •  incise 2", CORAL),
]
for i,(a,b,col) in enumerate(rows):
    y=ty+.58+i*.58
    line(s,tx+.15,y-.10,tx+tw-.15,y-.10,LINE,.65)
    text(s,a,tx+.20,y,1.50,.27,11.5,col,True,margin=0)
    text(s,b,tx+1.78,y,5.10,.32,11.5,WHITE,False,margin=0)
    
box(s,8.02,1.83,4.70,2.54,PANEL,LINE)
text(s,"NSIGHT COMPUTE • SAMPLE LAUNCHES",8.27,2.06,4.15,.26,10,CYAN,True,margin=0)
text(s,"Contact: 65,536 launched threads\n73.7% achieved occupancy\nFEM: 14,016 launched threads\n40.7% achieved occupancy",
     8.28,2.54,4.12,1.42,12,WHITE,False,margin=0)
box(s,8.02,4.57,4.70,1.86,PANEL,LINE)
text(s,"READ THE COUNTS CAREFULLY",8.27,4.78,4.15,.26,10,AMBER,True,margin=0)
text(s,"Launch counts confirm CUDA execution, not whole-run GPU utilization or speedup. CG dForce repeats through solver iterations; the crack walk is single-threaded.",
     8.28,5.20,4.16,.92,11,WHITE,False,margin=0)
text(s,"Audit companion: 150 steps, exit 0, one tear; 630,044 checked comparisons / 0 mismatches (some stages not checked).",
     .81,6.60,11.85,.27,10.3,MUTED,True,margin=0)
notes(s, "These are CUDA kernel launch counts from the Nsight Systems profile of the combined scene. They prove CUDA work from collision, contact, FEM, solver vectors, and tearing ran in one process. "
      "The counts are not necessarily one-per-frame: contact work was active in only a subset of steps, while CG differential-force kernels run many times. "
      "The byte totals are whole-process aggregates including initialization and the tear; the report does not attribute each copy to an exact phase. "
      "Nsight Compute sampled one contact kernel and one FEM kernel. The launched thread count is grid-wide, not the number executing simultaneously, and achieved occupancy is not whole-run GPU utilization. "
      "The companion stage audit checked 630,044 comparisons with zero mismatches, but some stages were not checked and the reference comparison is not an independent physical oracle. "
      "This capture dates to 17 Nov; later scene/tearing edits require a fresh trace before making claims about the newest build.")

# 10 — Legacy CPU verification + benchmark
s = base("After mid-sem • visual / numerical cross-check", "A legacy SOFA scene also deforms under tool contact",
         "0:55", 10, "This is a CPU baseline in `sofa_og`; it checks visible contact-driven motion, not CUDA FEM.")
box(s,.60,1.83,6.15,4.78,PANEL,LINE)
text(s,"OLD CHECKOUT • CPU Vec3 FEM + STOCK PENALTY CONTACT",.87,2.05,5.55,.28,10,CYAN,True,margin=0)
# chart axes and grid
cx, cy, cw, ch = 1.07, 2.70, 5.20, 2.53
for frac in [0,.25,.5,.75,1]:
    yy=cy+ch*(1-frac)
    line(s,cx,yy,cx+cw,yy,LINE,.55)
    text(s,f"{frac*.18:.2f}",.70,yy-.08,.31,.17,8,FAINT,False,PP_ALIGN.RIGHT,margin=0)
line(s,cx,cy,cx,cy+ch,FAINT,.8)
line(s,cx,cy+ch,cx+cw,cy+ch,FAINT,.8)
times=[0,.2,.4,.6,.8,1.0,1.2,1.4,1.6,1.8]
disp=[0,0,0,0,.14488,.15922,.16896,.15356,.13037,.11631]
pts=[]
for t,d in zip(times,disp):
    px=cx+cw*t/1.8
    py=cy+ch*(1-d/.18)
    pts.append((px,py))
for i in range(len(pts)-1): line(s,*pts[i],*pts[i+1],CYAN,2.4)
for px,py in pts: shape(s,MSO_SHAPE.OVAL,px-.045,py-.045,.09,.09,CYAN)
text(s,"simulation time (s)",2.51,5.35,2.40,.20,9,MUTED,False,PP_ALIGN.CENTER,margin=0)
text(s,"peak 0.169 scene units at 1.2 s",1.17,5.73,4.95,.28,14,WHITE,True,PP_ALIGN.CENTER,margin=0)
box(s,7.00,1.83,5.72,2.04,PANEL,LINE)
text(s,"SEPARATE 100×100 CPU / CUDA BENCHMARK",7.28,2.06,5.12,.30,10,AMBER,True,margin=0)
text(s,"5,000 steps",7.28,2.53,1.55,.27,12,MUTED,True,margin=0)
text(s,"CPU  118.43 s",7.28,2.91,2.08,.38,18,WHITE,True,margin=0)
text(s,"CUDA  10.24 s",9.74,2.91,2.30,.38,18,CYAN,True,margin=0)
pill(s,"11.57× scene-level speedup",8.28,3.42,2.85,CYAN,PANEL2,10)
box(s,7.00,4.06,5.72,2.55,PANEL2)
text(s,"HOW TO READ THESE CHECKS",7.28,4.30,4.9,.28,10,CYAN,True,margin=0)
bullet(s,"Legacy CPU run: 100 steps, dt = 0.02 s; tissue moved and relaxed as the tool retracted.",7.28,4.76,5.08,11.5,WHITE,CYAN,.50)
bullet(s,"100×100 speedup is a different batch scene; it is not the combined tearing scene or GUI FPS.",7.28,5.45,5.08,11.5,WHITE,AMBER,.52)
text(s,"Legacy run used a Debug build (≈4.9 steps/s); neither test establishes 60 FPS or clinical tissue accuracy.",
     .86,6.72,11.55,.20,9.5,FAINT,False,margin=0)
notes(s, "For the legacy-checkout check, I created a CPU-only Vec3 scene using the stock CPU penalty response. "
      "The tissue's maximum nodal displacement grew to about 0.169 scene units by 1.2 seconds while the tool pressed, then fell as the tool retracted. This shows that the old SOFA CPU path deforms under contact. It is not evidence that Purushottam's CUDA FEM ran in that scene. "
      "The 11.57-times figure comes from a separate 100 by 100 CPU/CUDA batch benchmark of 5,000 steps. It is scene-level speedup on that synthetic workload, not GUI frame rate and not the tearing scene. The legacy build is Debug and much slower.")

# 11 — Deliverable status
s = base("End-of-semester deliverable", "Integration is demonstrated; the full project target is not yet met",
         "0:45", 11, "Expected: GPU-supported, physically plausible tissue deformation and tearing at interactive rates.")
box(s,.62,1.92,5.87,3.92,PANEL,LINE)
text(s,"ACHIEVED ON THE SYNTHETIC SCENE",.92,2.19,5.05,.29,11,GREEN,True,margin=0)
bullet(s,"GPU broad / narrow collision and contact data path",.94,2.78,5.06,14,WHITE,GREEN,.38)
bullet(s,"CUDA penalty response + Purushottam FEM in solver pass",.94,3.42,5.06,14,WHITE,GREEN,.48)
bullet(s,"Akshit tearing instantiated in the same run",.94,4.13,5.06,14,WHITE,GREEN,.38)
bullet(s,"Nsight confirms CUDA launches; one tear demonstrated",.94,4.77,5.06,14,WHITE,GREEN,.45)
box(s,6.82,1.92,5.87,3.92,PANEL,LINE)
text(s,"NOT YET ESTABLISHED",7.12,2.19,5.05,.29,11,CORAL,True,margin=0)
bullet(s,"Arfin's current constraint-based response integration",7.14,2.78,5.06,14,WHITE,CORAL,.48)
bullet(s,"Stable, smooth crack growth across repeated cases",7.14,3.48,5.06,14,WHITE,CORAL,.48)
bullet(s,"Representative 3D brain tissue / calibrated material",7.14,4.18,5.06,14,WHITE,CORAL,.48)
bullet(s,"≥60 FPS in GUI on representative workload",7.14,4.89,5.06,14,WHITE,CORAL,.42)
text(s,"Claim I can defend: the integrated GPU path executes and deforms/tears a synthetic scene; broader correctness, realism, and target speed remain open.",
     .88,6.20,11.55,.54,13,AMBER,True,PP_ALIGN.CENTER,margin=0)
notes(s, "The end-semester deliverable was meant to be an integrated tissue simulation path. The core integration is demonstrated on a synthetic scene: GPU collision, CUDA penalty response, CUDA FEM and the tearing component run together, and Nsight saw their kernels. "
      "I should not claim the whole research target is complete. The current response remains penalty based, the tearing visuals and bug fixes are unfinished, the tissue model is synthetic, and no representative interactive 60 FPS result is established.")

# 12 — Plan
s = base("Plan to completion", "Three remaining workstreams close the gap to the deliverable",
         "0:45", 12, "Correctness first; then re-profile the current code and optimize from measured costs.")
plans=[
    ("01", "FIX TEARING", "Find and fix Akshit's plugin bugs. Stabilize post-tear mesh and visuals; verify growing cuts and repeated tears.", CORAL),
    ("02", "INTEGRATE CONSTRAINT RESPONSE", "Connect Arfin's current iterative constraints to the tissue solve. Compare with CUDA penalty contact.", AMBER),
    ("03", "VALIDATE + PROFILE", "Add regressions and memory/race checks. Test representative tissue, capture a fresh Nsight trace, and tune toward 60 FPS.", CYAN),
]
for i,(num,head,body,col) in enumerate(plans):
    y=1.92+i*1.39
    box(s,.62,y,12.10,1.15,PANEL,LINE)
    text(s,num,.91,y+.24,.60,.48,23,col,True,margin=0)
    text(s,head,1.70,y+.18,3.10,.28,11,col,True,margin=0)
    text(s,body,4.58,y+.17,7.70,.72,12.5,WHITE,False,margin=0)
box(s,.62,6.30,12.10,.47,PANEL2)
text(s,"Deliverable finish line: stable integrated response + tearing, verified correctness, and measured performance on a representative workload.",
     .88,6.41,11.57,.22,11,WHITE,True,PP_ALIGN.CENTER,margin=0)
notes(s, "The remaining work is in three tracks. First, fix the tearing plugin issues and validate stable visible growth and repeated topology updates. Second, integrate Arfin's current constraint-based contact response as a distinct response method, preserving penalty response as a baseline for comparison. Third, broaden correctness checks, test representative tissue and current code, collect a fresh Nsight profile, then optimize measured bottlenecks against the 60 FPS target. Close with this sequence and stop; the talk is timed to ten minutes.")


PRESENTER_GUIDE = [
    {
        "title": "Project and scope", "duration": "0:30",
        "explanation": "Introduce the BTP, course, supervisor, and collaborators. Define your work as integrating CUDA FEM, GPU collision/contact, and tearing in SOFA. The small flow graphic is a topic map, not a literal ordering of kernels.",
        "say": "Good morning. I’m Sankalp Omkar, presenting my BTP for COD492, supervised by Prof. Rahul Narain, with Purushottam, Arfin, and Akshit as technical collaborators. After mid-sem, my work focused on connecting CUDA finite-element forces, GPU collision and contact, and the tearing plugin within one SOFA simulation. I’ll show the control flow, the memory handoffs, the profiler evidence, and what remains.",
        "transition": "First, the integration problem."
    },
    {
        "title": "Problem statement", "duration": "0:50",
        "explanation": "GPU FEM and GPU collision previously existed as separate components. The project needed a connected timestep where the output of detection feeds contact response and deformation, while limiting avoidable bulk-data round trips. Sixty FPS remains a target, not an established result.",
        "say": "The target is real-time, physically plausible tissue deformation and tearing in SOFA. At the start, GPU FEM and GPU collision had been tested as separate components. If each component copies the mesh to the GPU, computes, and copies it all back before the next stage, data movement can erase the benefit. The integration goal is to connect detection, contact loading, elastic forces, solver updates, and tearing in one SOFA timestep. The 60 FPS target has not yet been established on a representative interactive tissue scene.",
        "transition": "At mid-sem, I was still reading the starting code."
    },
    {
        "title": "Mid-sem starting point", "duration": "0:50",
        "explanation": "Your work began after mid-sem. Before then, you had mainly read Purushottam’s CUDA FEM. The integration task then included Arfin’s GPU collision detection and Akshit’s separate tearing plugin. Clearly distinguish that existing penalty response from Arfin’s current constraint-based response, which remains future work.",
        "say": "At mid-sem, I had mainly read Purushottam’s CUDA FEM code; my implementation work began afterward. Purushottam’s component supplies triangular FEM force and tangent calculations. Arfin’s work supplies GPU broad- and narrow-phase collision detection. Akshit’s separate plugin supplies stress-driven crack selection and mesh splitting. My task became connecting these around the same SOFA tissue state and timestep. One important boundary is that the current combined scene uses CUDA penalty contact. Arfin’s current-semester constraint-based response is still to be integrated.",
        "transition": "Here is the full timestep at a high level."
    },
    {
        "title": "Integrated timestep", "duration": "0:50",
        "explanation": "SOFA controls animation, collision-model dispatch, implicit-solver iterations, and topology. CUDA kernels compute bounds, narrow contacts, forces, FEM terms, vector operations, and tearing stages. Pair-list dispatch and topology edits create explicit host/device boundaries; this is a hybrid connected path, not one kernel or a transfer-free path.",
        "say": "SOFA begins the timestep on the CPU, updates the tool pose, and dispatches collision models. CUDA computes bounds and broad-phase candidates. The compact model-pair list returns to SOFA for dispatch, then GPU narrow phase evaluates surface features and creates contact data. During the implicit solve, CPU code controls the iterations while CUDA computes contact and FEM force terms and operates on solver vectors. Tearing consumes FEM stress and runs device stages; SOFA then commits the changed topology on the host. So the components are connected within one timestep, but CPU orchestration and synchronization remain part of the design.",
        "transition": "The next slide spells out the CPU and GPU responsibility phase by phase."
    },
    {
        "title": "Qualitative control-flow evidence", "duration": "0:45",
        "explanation": "Use the table row by row: host model-pair dispatch after GPU broad phase; GPU feature contacts kept device-side in this scene; CPU solver control with CUDA force/tangent/vector kernels; and CUDA tearing stages followed by SOFA’s host topology commit. It shows how stage outputs reach the next stage, while preserving the actual handoffs.",
        "say": "This table makes the integration qualitative. In broad phase, SOFA supplies model objects, CUDA computes bounds and candidate pairs, and the compact pair IDs return for host dispatch. In narrow phase, CUDA tests the selected indexed surfaces and keeps detailed contacts on the device in this scene. The CPU controls the implicit solver, while CUDA contact, FEM, and vector kernels calculate the force and tangent work. For tearing, CUDA processes stress and split buffers, but SOFA owns the topology commit and rebuild. The result is one connected flow with specific host handoffs, not independent demos.",
        "transition": "The next slide shows which data live in which memory and what the profiler counted."
    },
    {
        "title": "GPU memory residency and transfers", "duration": "0:45",
        "explanation": "Bulk CUDA arrays use device global memory; kernels use shared memory or registers/local storage only for temporary work. The source passes device pointers between CUDA operations where configured, including device-resident detailed contacts. The combined 150-step Nsight trace recorded 33.576 MB D2H, 24.453 MB H2D, and 39.875 MB D2D across startup, steps, and the topology-changing tear. These totals are not phase- or payload-attributed and do not isolate copy time, so they confirm transfers occurred but do not by themselves establish their runtime cost.",
        "say": "The mesh state, collision workspaces, contact records, FEM stress, and tearing buffers use GPU global memory for their CUDA operations. Shared memory and registers are temporary kernel scratch, not storage for the whole tissue. Source code passes device pointers between GPU phases where supported, and this scene keeps detailed contacts on the device. Nsight still recorded about 33.6 megabytes device-to-host, 24.5 host-to-device, and 39.9 device-to-device for the complete run, including setup and the tear. The trace does not assign every copy to a phase or payload, or isolate its time. So I can say the configured CUDA stages reuse device data without deliberate full-mesh staging between them; the measured totals alone do not show whether copies dominate runtime.",
        "transition": "With that dataflow established, I’ll explain how contact becomes tissue deformation."
    },
    {
        "title": "Contact response, FEM, and solver", "duration": "1:10",
        "explanation": "Narrow phase produces feature IDs, interpolation weights, a normal, and a gap. Penalty contact turns penetration into a repulsive force. FEM adds elastic restoring forces: stretching pulls back toward rest shape; compression resists shortening. The implicit solver combines forces. During CG, addDForce(dx) estimates tangent force changes for trial displacements; it does not itself move the tissue. The current contact response is penalty-based.",
        "say": "Detection produces a contact record, not a force. It identifies the surface features, their interpolation weights, a normal, and the gap. The CUDA penalty field applies a repulsive load when the gap is smaller than the contact distance; the load increases with penetration and acts oppositely on the two surfaces. FEM adds internal elastic force. Stretching pulls the deformed mesh toward its rest shape; compression resists shortening and pushes outward. The implicit solver combines contact, internal, and external forces. During conjugate gradient, trial displacement dx is used by addDForce to estimate a force change for the linearized solve. Once the solver converges, state kernels update positions and velocities. This scene uses penalty response; Arfin’s constraint response remains future work.",
        "transition": "The FEM stress from that deformation feeds the tearing path."
    },
    {
        "title": "Tearing integration", "duration": "0:55",
        "explanation": "The stress-driven path selects a seed using threshold and K1–K5, traces neighboring triangles, splits/incises the mesh, then commits topology through SOFA. One tear occurred at frame 43 in a 150-step combined run. That proves the tearing path was invoked with collision and FEM, but not robust growth or visual stability. The crack walk is sequential, and topology mutation is host-side.",
        "say": "Tearing follows FEM stress calculation. The plugin applies its threshold and K1–K5 selection stages, then traces adjacent triangles to form a crack path. Split and incise stages alter the mesh, after which SOFA commits the new topology and updates dependent components. In the combined synthetic scene, one tear occurred at frame 43 of 150 steps. This shows Akshit’s tearing path ran with GPU collision and FEM in one scene. It does not establish smooth progressive growth, repeatability, or post-tear visual stability. Also, the crack walk is sequential rather than massively parallel, and the topology commit is on the host.",
        "transition": "Nsight provides independent evidence that the GPU kernels launched."
    },
    {
        "title": "Nsight kernel evidence", "duration": "1:00",
        "explanation": "The 17 November Nsight Systems trace counted kernels in broad and narrow phase, penalty response, FEM, solver vectors, and tearing. Launch counts are workload observations, not one-per-frame measures; CG differential-force kernels repeat. Nsight Compute occupancy and launched-thread counts refer to sampled launches, not whole-run utilization or simultaneous threads. The numerical audit checked 630,044 comparisons with zero mismatches, but some stages were not checked. The capture predates later code changes.",
        "say": "These counts come from Nsight Systems for the combined 150-step synthetic run. It observed CUDA launches in broad phase, narrow phase, contact response, FEM, solver vectors, and tearing. They are execution counts, not one launch per phase per frame: contact ran only when pairs were active, while differential-force kernels repeated during solver iterations. Nsight Compute profiled individual contact and FEM launches; its thread counts and occupancy are not whole-run GPU utilization. The companion audit reported 630,044 checked comparisons with zero mismatches, although some stages were not checked. This is runtime evidence for GPU use and limited parity checks, not proof of complete physical correctness. The capture is from 17 November, so the latest code needs a fresh profile.",
        "transition": "I separately checked the legacy CPU deformation scene and a different batch benchmark."
    },
    {
        "title": "Visual and numerical cross-checks", "duration": "0:55",
        "explanation": "The legacy sofa_og test is CPU Vec3 FEM with stock penalty contact; its peak displacement near 0.169 scene units at 1.2 s verifies that the old CPU scene deforms, not that CUDA FEM ran there. The 11.57× result is a separate 100×100 CPU/CUDA batch test over 5,000 steps, not GUI FPS or the combined tearing scene. The legacy build was Debug.",
        "say": "I also created a CPU-only deformation scene in the original SOFA checkout. The tissue moved under tool contact, reaching about 0.169 scene units of maximum displacement at 1.2 seconds before relaxing as the tool retracted. That validates the legacy CPU scene, not Purushottam’s CUDA FEM. The 11.57-times speedup is from a separate 100 by 100 batch benchmark over 5,000 steps. It is not GUI frame rate and not a benchmark of the combined tearing pipeline. The old checkout test used a Debug build. These checks support specific claims about deformation and batch performance, but not the 60 FPS target or tissue realism.",
        "transition": "Taken together, here is the current status against the deliverable."
    },
    {
        "title": "Deliverable status", "duration": "0:45",
        "explanation": "The integrated synthetic path is demonstrated: GPU collision, CUDA penalty response, CUDA FEM, solver kernels, and tearing in the same run. Still open are Arfin’s constraint response, stable tear growth, representative tissue/material calibration, and measured interactive performance. Be explicit that the overall project target is not yet complete.",
        "say": "The integrated synthetic path is demonstrated: GPU collision, CUDA penalty response, CUDA FEM, solver work, and Akshit’s tearing component run in the same scene, and one tear was observed. Nsight confirms CUDA launches. The full project target is not yet achieved. Arfin’s current constraint-based response remains to be integrated, tearing stability needs more work, and representative brain tissue plus interactive 60 FPS have not been validated. My defensible result is successful integration on a synthetic scene, with correctness, realism, and performance work still open.",
        "transition": "I’ll close with the order of the remaining work."
    },
    {
        "title": "Plan to completion", "duration": "0:45",
        "explanation": "Prioritize correctness: fix tearing bugs and verify a stable growing cut and repeated topology edits; then connect Arfin’s constraint response and compare it against penalty contact; finally expand regression and memory/race checks, test representative tissue, profile the latest code, and optimize measured bottlenecks.",
        "say": "I have three workstreams left. First, fix the tearing-plugin issues and verify stable post-tear geometry, visible cut growth, and repeatable topology updates. Second, integrate Arfin’s constraint-based response into the tissue solve and compare it with the penalty baseline. Third, run broader regression and memory/race checks, validate on representative tissue, capture a fresh Nsight trace, and optimize from measured bottlenecks. The finish line is verified integration, stable tearing, and measured performance on a representative workload. Thank you.",
        "transition": "End here and take questions."
    },
]

def markdown_block(text_value):
    return "\n".join(text_value.splitlines())


for index, (slide, guide) in enumerate(zip(prs.slides, PRESENTER_GUIDE), 1):
    notes(slide, f"Slide {index} — {guide['duration']}\n\n{guide['say']}")

guide_lines = [
    "# 10-Minute BTP Presentation: Slidewise Explanation and Talk Track",
    "",
    "The talk tracks below match the speaker notes embedded in the PowerPoint. The explanation under each slide is preparation context, not extra speech. The allotted times add up to exactly 10 minutes; rehearse the spoken section and keep the explanation for questions.",
    "",
]
for index, guide in enumerate(PRESENTER_GUIDE, 1):
    guide_lines.extend([
        f"## Slide {index}: {guide['title']} ({guide['duration']})",
        "",
        "### What this slide means",
        "",
        guide["explanation"],
        "",
        "### What to say",
        "",
        markdown_block(guide["say"]),
        "",
        f"**Transition:** {guide['transition']}",
        "",
    ])

GUIDE_OUT.write_text("\n".join(guide_lines), encoding="utf-8")
prs.save(OUT)
print(f"Wrote {OUT} ({len(prs.slides)} slides)")
print(f"Wrote {GUIDE_OUT}")
