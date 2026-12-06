// Xuất reports/REPORT.md → reports/Bao_cao_DATN_Fall_Detection.docx (A4, Times New Roman).
//   npm install docx            (một lần, ở thư mục bất kỳ có trong NODE_PATH, hoặc ngay trong repo)
//   node scripts/make_report_docx.js
// Hình: chèn sau đoạn văn nhắc tới tên tệp trong reports/figures/ (và ảnh giao diện khi nhắc figures/ui/).
// PDF: mở bản .docx bằng Word → Lưu dưới dạng PDF (hoặc scripts dùng Word COM).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType,
  ShadingType, BorderStyle, AlignmentType, ImageRun, LevelFormat, Footer, PageNumber,
  TableOfContents, PageBreak,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const MD = path.join(ROOT, "reports", "REPORT.md");
const OUT = process.argv[2] || path.join(ROOT, "reports", "Bao_cao_DATN_Fall_Detection.docx");
const FIG = path.join(ROOT, "reports", "figures");
const FONT = "Times New Roman";
const PAGE_W = 11906, MARGIN_L = 1701, MARGIN_R = 1134; // A4, lề trái 3 cm, phải 2 cm
const CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R;
const UI_FIGS = ["dashboard.png", "evaluation_f07.png", "settings.png"];

// ---------- inline: **đậm**, *nghiêng*, `mã` ----------
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(...runs(t.slice(2, -2), { ...base, bold: true }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: 20, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), ...base, italics: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}

function imagePara(file, caption) {
  const { w, h, data } = pngSize(file);
  const maxW = 500; // px ở 96 dpi ≈ 13,2 cm
  const width = Math.min(maxW, w), height = Math.round((h * width) / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "png", data, transformation: { width, height },
        altText: { title: caption, description: caption, name: path.basename(file) } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: caption, italics: true, size: 22 })] }),
  ];
}

let figNo = 0;
const usedFigs = new Set();
function figuresFor(text) {
  const out = [];
  const names = [...text.matchAll(/(\d\d[a-z]?_[a-z0-9_]+\.png)/g)].map((m) => m[1]);
  for (const n of names) {
    const f = path.join(FIG, n);
    if (!fs.existsSync(f) || usedFigs.has(n)) continue;
    usedFigs.add(n);
    out.push(...imagePara(f, `Hình ${++figNo}. ${n}`));
  }
  if (/figures\/ui\//.test(text)) {
    for (const n of UI_FIGS) {
      const f = path.join(FIG, "ui", n);
      if (!fs.existsSync(f) || usedFigs.has("ui/" + n)) continue;
      usedFigs.add("ui/" + n);
      out.push(...imagePara(f, `Hình ${++figNo}. Giao diện: ${n.replace(".png", "")}`));
    }
  }
  return out;
}

// ---------- bảng ----------
const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };
function splitRow(line) {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
}
function table(lines) {
  const rows = lines.filter((l, i) => !(i === 1 && /^\|?\s*:?-+/.test(l))).map(splitRow);
  const n = Math.max(...rows.map((r) => r.length));
  // độ rộng cột theo độ dài chữ (giới hạn), tổng = CONTENT_W
  const len = Array.from({ length: n }, (_, j) => Math.min(60, Math.max(6, ...rows.map((r) => (r[j] || "").length))));
  const tot = len.reduce((a, b) => a + b, 0);
  const widths = len.map((l) => Math.floor((CONTENT_W * l) / tot));
  widths[n - 1] += CONTENT_W - widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, i) => new TableRow({
      tableHeader: i === 0, cantSplit: true,
      children: widths.map((w, j) => new TableCell({
        borders, width: { size: w, type: WidthType.DXA },
        shading: i === 0 ? { fill: "DCE6F2", type: ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 40, bottom: 40, left: 80, right: 80 },
        children: [new Paragraph({ spacing: { before: 0, after: 0, line: 260 },
          children: runs(r[j] || "", { size: 21, ...(i === 0 ? { bold: true } : {}) }) })],
      })),
    })),
  });
}

// ---------- chuyển markdown ----------
function convert(md) {
  const L = md.replace(/\r/g, "").split("\n");
  const body = [];
  let i = 0;
  // Tiêu đề trang bìa
  const h1 = L[0].replace(/^#\s+/, "");
  body.push(new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "BÁO CÁO KẾT QUẢ THỰC NGHIỆM" })] }));
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 },
    children: [new TextRun({ text: h1.replace(/^Báo cáo kết quả thực nghiệm\s*—\s*/i, ""), size: 28, bold: true })] }));
  body.push(new TableOfContents("Mục lục", { hyperlink: true, headingStyleRange: "1-2" }));
  body.push(new Paragraph({ children: [new PageBreak()] }));
  i = 1;
  while (i < L.length) {
    const line = L[i];
    if (!line.trim()) { i++; continue; }
    let m;
    const isList = /^(\s*)([-*]|\d+[.)]|\d+b\.)\s+/.test(line);
    if (!isList) inOrdered = false;
    if ((m = line.match(/^(#{2,4})\s+(.*)$/))) {
      const lvl = m[1].length;
      const text = m[2].replace(/\s+—\s+`[^`]+`.*$/, "").replace(/`/g, "");
      body.push(new Paragraph({ heading: lvl === 2 ? HeadingLevel.HEADING_1 : lvl === 3 ? HeadingLevel.HEADING_2 : HeadingLevel.HEADING_3,
        children: [new TextRun({ text })] }));
      body.push(...figuresFor(m[2]));
      i++; continue;
    }
    if (line.trim().startsWith("|")) {
      const block = [];
      while (i < L.length && L[i].trim().startsWith("|")) block.push(L[i++]);
      body.push(table(block));
      body.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
      continue;
    }
    if (line.startsWith(">")) {
      const block = [];
      while (i < L.length && L[i].startsWith(">")) block.push(L[i++].replace(/^>\s?/, ""));
      for (const b of block.filter((x) => x.trim())) {
        const bm = b.match(/^-\s+(.*)$/);
        body.push(new Paragraph({ indent: { left: 567 }, ...(bm ? { numbering: { reference: "bullets", level: 1 } } : {}),
          border: { left: { style: BorderStyle.SINGLE, size: 12, color: "8EAADB", space: 8 } },
          children: runs(bm ? bm[1] : b, { italics: false, size: 23 }) }));
      }
      continue;
    }
    if ((m = line.match(/^(\s*)([-*]|\d+[.)]|\d+b\.)\s+(.*)$/))) {
      const indent = m[1].length;
      const ordered = /\d/.test(m[2]);
      const level = indent >= 4 ? 2 : indent >= 2 ? 1 : 0;
      const ref = ordered && level === 0 ? "numbers" : "bullets";
      if (ordered && level === 0 && !inOrdered) { listInstance++; inOrdered = true; }
      body.push(new Paragraph({ numbering: { reference: ref, level: ordered && level === 0 ? 0 : level, instance: ordered ? listInstance : undefined },
        spacing: { after: 60 }, children: runs(m[3]) }));
      body.push(...figuresFor(m[3]));
      i++; continue;
    }
    // đoạn văn thường (gộp các dòng liền nhau)
    const para = [line];
    i++;
    while (i < L.length && L[i].trim() && !/^(#|\||>|\s*([-*]|\d+[.)])\s)/.test(L[i])) para.push(L[i++]);
    const text = para.join(" ");
    body.push(new Paragraph({ spacing: { after: 120 }, alignment: AlignmentType.JUSTIFIED, children: runs(text) }));
    body.push(...figuresFor(text));
  }
  return body;
}
let listInstance = 0, inOrdered = false;

const md = fs.readFileSync(MD, "utf8");
const children = convert(md);
const doc = new Document({
  creator: "DATN Fall Detection",
  title: "Báo cáo kết quả thực nghiệm — Phát hiện té ngã qua camera",
  styles: {
    default: { document: { run: { font: FONT, size: 24 }, paragraph: { spacing: { line: 300 } } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 36, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 2400, after: 240 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "2F5496" }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, italics: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [0, 1, 2].map((l) => ({ level: l, format: LevelFormat.BULLET, text: ["•", "–", "◦"][l],
        alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567 * (l + 1), hanging: 283 } } } })) },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 567, hanging: 340 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 },
      margin: { top: 1134, bottom: 1134, left: MARGIN_L, right: MARGIN_R } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 20 })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log(`→ ${path.relative(ROOT, OUT)} (${figNo} hình)`);
});
