import fs from "node:fs";

const html = fs.readFileSync("src/index.html", "utf8");
const js = fs.readFileSync("src/main.js", "utf8");
const errors = [];

const ids = new Map();
for (const m of html.matchAll(/\bid="([^"]+)"/g)) {
  ids.set(m[1], (ids.get(m[1]) || 0) + 1);
}
for (const [id, count] of ids) {
  if (count > 1) errors.push("duplicate id in index.html: " + id);
}

const referenced = new Set();
for (const m of js.matchAll(/\$\("([^"]+)"\)/g)) referenced.add(m[1]);
for (const m of js.matchAll(/getElementById\("([^"]+)"\)/g)) referenced.add(m[1]);
for (const id of referenced) {
  if (!ids.has(id)) errors.push("main.js references missing id: " + id);
}

const symbols = new Set([...html.matchAll(/<symbol[^>]*id="(i-[^"]+)"/g)].map((m) => m[1]));
for (const m of html.matchAll(/href="#(i-[^"]+)"/g)) {
  if (!symbols.has(m[1])) errors.push("index.html references missing icon: " + m[1]);
}

if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
console.log("frontend checks passed: " + ids.size + " html ids, " + symbols.size + " icons");
