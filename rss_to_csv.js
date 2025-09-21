// rss_to_csv.js — récupère en continu les news BTC depuis CryptoPanic
// Boucle toutes les 15s et append dans live_raw.csv

import fs from "fs";
import Parser from "rss-parser";

const parser = new Parser();
const FEED_URL = "https://cryptopanic.com/news/rss/?currencies=BTC";
const OUT_FILE = "live_raw.csv";
const INTERVAL_MS = 15000; // 15 secondes

// Pour éviter les doublons
const seen = new Set();

async function fetchAndSave() {
  try {
    const feed = await parser.parseURL(FEED_URL);

    if (!feed.items || feed.items.length === 0) {
      console.log("[INFO] Pas de news dans le flux.");
      return;
    }

    const newLines = [];
    for (const it of feed.items) {
      const ts = new Date(it.isoDate || Date.now()).toISOString();
      const title = (it.title || "").replace(/"/g, '""');
      const link = (it.link || "").replace(/"/g, '""');
      const summary = (it.contentSnippet || "").replace(/"/g, '""');
      const source = (it.creator || it.author || "").replace(/"/g, '""');

      const sig = ts + "|" + title;
      if (seen.has(sig)) continue;
      seen.add(sig);

      newLines.push(`"${ts}","${title}","${link}","${summary}","${source}"`);
      console.log(`[NEWS] ${ts} > ${title}`);
    }

    if (newLines.length > 0) {
      // si le fichier n’existe pas encore -> header
      if (!fs.existsSync(OUT_FILE)) {
        fs.writeFileSync(OUT_FILE, "datetime,title,url,summary,source\n", "utf8");
      }
      fs.appendFileSync(OUT_FILE, newLines.join("\n") + "\n", "utf8");
      console.log(`[SAVED] ${newLines.length} nouvelles news ajoutées.`);
    }
  } catch (err) {
    console.error("[ERROR] RSS fetch failed:", err.message);
  }
}

// Première exécution immédiate
await fetchAndSave();

// Boucle toutes les 15 secondes
setInterval(fetchAndSave, INTERVAL_MS);
