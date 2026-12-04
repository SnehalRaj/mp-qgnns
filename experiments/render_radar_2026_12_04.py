"""Render the 4 Dec 2026 radar MVP results as plots and a short PDF."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "radar_2026_12_04"
OUT = ROOT / "output" / "pdf"
PLOTS = OUT / "plots"


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def savefig(name):
    p = PLOTS / name
    plt.tight_layout()
    plt.savefig(p, dpi=180, bbox_inches="tight")
    plt.close()
    return p


def make_plots(n, s, r):
    PLOTS.mkdir(parents=True, exist_ok=True)
    # Plot 1: a percentage gap is explicitly explained as extra tour length.
    methods = ["raw", "l2", "detached_l2"]
    labels = ["Original", "L2 normalize", "Detached L2"]
    vals = [n["summary"]["median"][m]["gap_transfer_n7_percent"] for m in methods]
    plt.figure(figsize=(7.2, 3.5))
    bars = plt.bar(labels, vals, color=["#365E8D", "#D95F59", "#E9A23B"])
    plt.ylabel("TSP-7 tour gap (%) - lower is better")
    plt.title("Normalization did not improve transfer")
    for b, v in zip(bars, vals):
        plt.text(b.get_x()+b.get_width()/2, v+0.05, f"{v:.2f}%", ha="center", fontsize=9)
    plt.ylim(0, max(vals)*1.25)
    p1 = savefig("normalization_transfer.png")

    methods = ["baseline", "one_se_compact", "transfer_aware"]
    labels = ["Fixed baseline", "Validation / compact (same)", "Transfer-aware"]
    gap = [s["summary"]["median"][m]["gap_transfer_n7_percent"] for m in methods]
    gates = [s["summary"]["median"][m]["gate_proxy_n6"] for m in methods]
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    ax.scatter(gates, gap, s=100, c=["#365E8D", "#E9A23B", "#8A5FBF"])
    offsets = [(5, 6), (5, -14), (5, 8)]
    for x, y, lab, offset in zip(gates, gap, labels, offsets):
        ax.annotate(lab, (x, y), xytext=offset, textcoords="offset points", fontsize=8)
    ax.set_xlabel("Two-register RBS gate proxy at TSP-6 - lower is cheaper")
    ax.set_ylabel("TSP-7 tour gap (%) - lower is better")
    ax.set_title("Cheaper structure, but worse larger-graph transfer")
    p2 = savefig("structure_tradeoff.png")

    sizes = r["sizes"]
    ratios = r["summary"]["ratios_mpqgnn_over_classical"]
    plt.figure(figsize=(7.2, 3.7))
    plt.plot(sizes, ratios["robust_forward"], "o-", label="Inference forward")
    plt.plot(sizes, ratios["robust_forward_backward"], "s-", label="Training forward + backward")
    plt.axhline(1, color="black", lw=1, ls="--")
    plt.xlabel("Number of TSP cities")
    plt.ylabel("MP-QGNN time / matched classical time")
    plt.title("CPU reduced-basis path is slower than a matched classical model")
    plt.legend(frameon=False)
    p3 = savefig("runtime_ratio.png")
    return p1, p2, p3


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#6B7280"))
    canvas.drawString(18*mm, 10*mm, "MP-QGNN research radar - 4 December 2026")
    canvas.drawRightString(192*mm, 10*mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(n, s, r, plots):
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / "mp_qgnn_radar_2026_12_04.pdf"
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Title2", parent=styles["Title"], fontName="Helvetica-Bold",
                              fontSize=22, leading=26, textColor=colors.HexColor("#17324D"), alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontName="Helvetica-Bold",
                              fontSize=15, leading=18, textColor=colors.HexColor("#17324D"), spaceBefore=8, spaceAfter=6))
    styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontSize=9.5, leading=13, spaceAfter=6))
    styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontSize=8, leading=10))
    styles.add(ParagraphStyle(name="Cellx", parent=styles["BodyText"], fontSize=7, leading=8.5, spaceAfter=0))
    styles.add(ParagraphStyle(name="CellHeadx", parent=styles["BodyText"], fontName="Helvetica-Bold",
                              fontSize=7, leading=8.5, textColor=colors.white, spaceAfter=0))
    doc = SimpleDocTemplate(str(pdf), pagesize=A4, leftMargin=18*mm, rightMargin=18*mm,
                            topMargin=16*mm, bottomMargin=17*mm)
    story = [Paragraph("Quantum ML radar: papers to experiments", styles["Title2"]),
             Spacer(1, 4*mm), Paragraph("A real-code MP-QGNN MVP report", styles["Heading3"]),
             Paragraph("All three projects use SnehalRaj/mp-qgnns and the repository's TSPQGNN path. A tour gap of 3% means the decoded tour is, on average, 3% longer than the known optimum. Lower is better. Gate counts are an RBS-operation proxy, not hardware depth.", styles["Bodyx"])]

    lit = [
        ["Rank", "Paper", "Why it matters", "Read"],
        ["1", "Train classically, deploy classically (30 Nov)", "Low-order-moment spoofers can match very large trained quantum generators under MMD; directly challenges weak TCDQ evaluation.", "READ"],
        ["2", "Learning QCBM structure with a transformer (1 Dec)", "Strong architecture search on continuous targets, but failure on structured discrete targets is the key warning for graph search.", "READ"],
        ["3", "Measurement normalization (2 Dec)", "A simple proposed barren-plateau intervention with a clean derivative-level control for MP-QGNNs.", "READ"],
        ["4", "Fewer parameters, longer runtimes (25 Nov)", "Makes wall-clock cost, not parameter count, the primary efficiency evidence.", "READ"],
    ]
    lit_wrapped = [[Paragraph(str(x), styles["CellHeadx"]) for x in lit[0]]]
    lit_wrapped += [[Paragraph(str(x), styles["Cellx"]) for x in row] for row in lit[1:]]
    t = Table(lit_wrapped, colWidths=[12*mm, 49*mm, 93*mm, 18*mm], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#17324D")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                           ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTNAME",(0,1),(-1,-1),"Helvetica"),
                           ("FONTSIZE",(0,0),(-1,-1),7.5),("LEADING",(0,0),(-1,-1),9.5),("VALIGN",(0,0),(-1,-1),"TOP"),
                           ("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#CBD5E1")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F4F7FA")])]))
    story += [Spacer(1, 3*mm), t, Spacer(1, 4*mm), Paragraph("What would count as a paper?", styles["H2x"])]
    score = [
        ["Project", "Paper chance", "Novelty", "Likely impact", "Decision"],
        ["Measurement-normalized MP-QGNN", "3/10", "4/10", "5/10", n["summary"]["decision"]],
        ["Gate-budgeted structure search", "5/10", "6/10", "6/10", s["summary"]["decision"]],
        ["Wall-clock crossover audit", "6/10", "4/10", "7/10", r["summary"]["decision"]],
    ]
    t = Table(score, colWidths=[67*mm, 26*mm, 21*mm, 28*mm, 24*mm], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#365E8D")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                           ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),8),
                           ("ALIGN",(1,1),(-1,-1),"CENTER"),("GRID",(0,0),(-1,-1),0.3,colors.HexColor("#CBD5E1")),
                           ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F4F7FA")])]))
    story += [t, Paragraph("Scores are judgment calls after this week's evidence. 'Impact' means how broadly the result could change evaluation or follow-up work, not citation forecasting.", styles["Smallx"]), PageBreak()]

    # One page per experiment, with plan, metric, result and plain-English figure.
    pages = [
        ("1. Measurement normalization", plots[0],
         "Mechanism: divide each node embedding by its L2 norm before the edge head. The detached control has the same forward values but blocks the derivative through that norm.",
         "Go: at least 30% better gradient-size slope, at least 10% relative transfer improvement, and 4/5 paired wins. Stop: fewer than 3/5 wins, less than 0.25 points gain, or disappearance under the control.",
         lambda: f"Decision: {n['summary']['decision']}. L2 changed the median TSP-7 gap from {n['summary']['median']['raw']['gap_transfer_n7_percent']:.2f}% to {n['summary']['median']['l2']['gap_transfer_n7_percent']:.2f}%, with {n['summary']['l2_paired_wins']}/{len(n['seeds'])} paired wins. Gradient-slope change was {n['summary']['gradient_slope_reduction_percent']:.1f}% (positive would be better)."),
        ("2. Gate-budgeted structure search", plots[1],
         "Mechanism: search compound width, particle order and depth; keep a replay top set; select the cheapest model within one standard error of the validation winner.",
         "Go: no more than 70% of the gate proxy, no more than 0.5 in-size gap points lost, and at least 4/5 transfer non-losses. Stop if transfer loses more than 1 point or selection is unstable.",
         lambda: f"Decision: {s['summary']['decision']}. The transfer-aware selection used {100*s['summary']['median_compact_gate_fraction']:.0f}% of the baseline gate proxy, changed in-size gap by {s['summary']['selected_in_size_delta_points']:+.2f} points and TSP-7 transfer by {s['summary']['selected_transfer_delta_points']:+.2f} points; it avoided a transfer loss in {s['summary']['paired_transfer_nonlosses']}/{len(s['seeds'])} seeds."),
        ("3. Wall-clock crossover audit", plots[2],
         "Mechanism: compare the real reduced-basis MP-QGNN path with a permutation-equivariant classical edge model whose parameter count is within 20%.",
         "Go: timing CV below 10%, a stable >3x or <0.5x ratio at three or more sizes, and a held-out scaling residual below 20%. Stop if CV remains above 20% after blocked measurement.",
         lambda: f"Decision: {r['summary']['decision']}. The MP-QGNN path took {min(r['summary']['ratios_mpqgnn_over_classical']['robust_forward_backward']):.1f}x to {max(r['summary']['ratios_mpqgnn_over_classical']['robust_forward_backward']):.1f}x the matched classical training-step time. Maximum block CV was {100*r['summary']['max_robust_cv']:.1f}%. This is CPU simulator evidence, not QPU latency."),
    ]
    for i, (title, img, mechanism, metric, result_fn) in enumerate(pages):
        story += [Paragraph(title, styles["H2x"]), Paragraph(mechanism, styles["Bodyx"]),
                  Paragraph(metric, styles["Bodyx"]), Image(str(img), width=165*mm, height=82*mm),
                  Spacer(1, 2*mm), Paragraph(result_fn(), styles["Bodyx"])]
        if i == 0:
            story.append(Paragraph("Interpretation: this does not refute the paper. It says the current MP-QGNN embeddings do not have the shrinking-measurement problem the simplified theorem targets, and normalization can disturb useful amplitude information.", styles["Bodyx"]))
        elif i == 1:
            story.append(Paragraph("Next test: put TSP-7 or a size-robust proxy into the search objective. A cheap architecture chosen only by TSP-6 validation is not yet a cross-size architecture.", styles["Bodyx"]))
        else:
            story.append(Paragraph("Interpretation: parameter matching is necessary but not sufficient. The interesting paper-scale result would add optimized kernels, memory, QPU calls, shots, queue time and monetary cost, then locate the true classical-to-quantum crossover.", styles["Bodyx"]))
        if i < len(pages)-1:
            story.append(PageBreak())

    story += [PageBreak(), Paragraph("Most actionable direction", styles["H2x"]),
              Paragraph("Build a generalization-first TCDQ spoofing audit: compare the new low-order-moment spoofer, the trained quantum generator and strong classical density models on cardinality and SNV data using unseen-support mass, coverage, held-out likelihood proxies and runtime. In parallel, keep MP-QGNN architecture search only if its objective explicitly rewards larger-graph transfer.", styles["Bodyx"]),
              Paragraph("Suggested collaborators after a reproducible benchmark exists: Giulio Crognaletti and Zoë Holmes - ask whether their spoofer can ingest the trained cardinality/SNV circuit samples and which higher-order statistics they expect to remain hard; Yuma Nakamura or Varinia Bernales - ask how to impose graph-size transfer in the circuit-token reward; Shabnam Jabeen and Leyan Lyu - ask to align wall-clock accounting and size-matched classical controls. No email was sent.", styles["Bodyx"])]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return pdf


def main():
    n, s, r = load("normalization"), load("search"), load("runtime")
    plots = make_plots(n, s, r)
    pdf = build_pdf(n, s, r, plots)
    print(pdf)


if __name__ == "__main__":
    main()
