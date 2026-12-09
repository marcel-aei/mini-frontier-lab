// Render every formula in the lesson notebooks with KaTeX and MathJax and fail on any error.
//
// KaTeX is the math engine of VS Code and JupyterLab's fast path, MathJax 3 is used by
// Google Colab, GitHub and classic Jupyter. A formula that passes both renders everywhere.
//
//   cd scripts/latex && npm ci && node check_latex.mjs            # all lessons
//   node scripts/latex/check_latex.mjs path/to/lesson.ipynb       # one notebook
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import katex from "katex";
import { mathjax } from "mathjax-full/js/mathjax.js";
import { TeX } from "mathjax-full/js/input/tex.js";
import { SVG } from "mathjax-full/js/output/svg.js";
import { liteAdaptor } from "mathjax-full/js/adaptors/liteAdaptor.js";
import { RegisterHTMLHandler } from "mathjax-full/js/handlers/html.js";
import { AllPackages } from "mathjax-full/js/input/tex/AllPackages.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");

// MathJax with only the packages Colab and GitHub load by default (base, ams, newcommand, ...),
// throwing on errors instead of drawing a red box.
const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const defaults = ["base", "ams", "newcommand", "noundefined", "require", "autoload", "configmacros"];
const tex = new TeX({
  packages: defaults.filter((p) => AllPackages.includes(p) && p !== "noundefined" && p !== "autoload"),
  formatError: (_jax, err) => {
    throw err;
  },
});
const mj = mathjax.document("", { InputJax: tex, OutputJax: new SVG({ fontCache: "none" }) });

function notebooks(args) {
  if (args.length) return args.map((a) => path.resolve(a));
  const out = [];
  const walk = (dir) => {
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
      const p = path.join(dir, e.name);
      if (e.isDirectory() && !e.name.startsWith(".") && e.name !== "node_modules") walk(p);
      else if (e.name.endsWith(".ipynb") && (p.includes(`${path.sep}lessons${path.sep}`) || p.includes(`${path.sep}templates${path.sep}`))) out.push(p);
    }
  };
  walk(ROOT);
  return out.sort();
}

// Markdown text without fenced code blocks and inline code spans, then $$...$$ and $...$.
function formulas(markdown) {
  const text = markdown.replace(/```[\s\S]*?```/g, "").replace(/`[^`\n]*`/g, "");
  const found = [];
  const rest = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, f) => {
    found.push({ tex: f.trim(), display: true });
    return " ";
  });
  for (const m of rest.matchAll(/(?<![\\$])\$([^$\n]+?)\$(?!\$)/g)) found.push({ tex: m[1].trim(), display: false });
  return found;
}

let total = 0;
const errors = [];
for (const file of notebooks(process.argv.slice(2))) {
  const nb = JSON.parse(fs.readFileSync(file, "utf8"));
  nb.cells.forEach((cell, i) => {
    if (cell.cell_type !== "markdown") return;
    const src = Array.isArray(cell.source) ? cell.source.join("") : cell.source;
    for (const f of formulas(src)) {
      total += 1;
      const where = `${path.relative(ROOT, file)} cell ${i}: ${f.display ? "$$" : "$"}${f.tex}${f.display ? "$$" : "$"}`;
      try {
        katex.renderToString(f.tex, { displayMode: f.display, throwOnError: true, strict: "error" });
      } catch (e) {
        errors.push(`KaTeX   ${where}\n        ${e.message}`);
      }
      try {
        mj.convert(f.tex, { display: f.display });
      } catch (e) {
        errors.push(`MathJax ${where}\n        ${e.message}`);
      }
    }
  });
}

for (const e of errors) console.error(e);
console.log(`${total} formulas checked with KaTeX ${katex.version} and MathJax ${mathjax.version}: ${errors.length} errors`);
process.exit(errors.length ? 1 : 0);
