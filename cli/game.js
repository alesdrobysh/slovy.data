const fs = require("fs");
const path = require("path");
const readline = require("readline");

const DATA_DIR = path.join(__dirname, "..", "output", "data");

function normalizeWord(word) {
  return word
    .trim()
    .toLowerCase()
    .replace(/’/g, "'")
    .replace(/ʼ/g, "'")
    .replace(/`/g, "'");
}

function main() {
  const args = process.argv.slice(2);
  const dataArg = args.find((a) => a.startsWith("--data="));
  const customDataDir = dataArg ? dataArg.split("=")[1] : null;
  const targetWordArg = args.find((a) => !a.startsWith("-"));

  if (!targetWordArg) {
    console.log("Выкарыстанне: node game.js [--data=folder] <сакрэтнае_слова>");
    return;
  }

  const dataDir = customDataDir ? path.resolve(process.cwd(), customDataDir) : DATA_DIR;

  const loadDataFromDir = (dir) => {
    const wordsPath = path.join(dir, "words.json");
    const vectorsPath = path.join(dir, "vectors.bin");

    if (!fs.existsSync(wordsPath) || !fs.existsSync(vectorsPath)) {
      console.error(`❌ Памылка: Файлы даных не знойдзены ў ${dir}`);
      process.exit(1);
    }

    const words = JSON.parse(fs.readFileSync(wordsPath, "utf-8"));
    const buffer = fs.readFileSync(vectorsPath);
    
    // Safely create Int8Array from Buffer
    const vectors = new Int8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    const dims = vectors.length / words.length;

    if (!Number.isInteger(dims)) {
      console.error(`❌ Памылка: Некарэктны памер вектараў (${vectors.length} / ${words.length} = ${dims})`);
      process.exit(1);
    }

    return { words, vectors, dims };
  };

  const { words, vectors, dims } = loadDataFromDir(dataDir);
  const targetWord = normalizeWord(targetWordArg);
  const targetIdx = words.indexOf(targetWord);

  if (targetIdx === -1) {
    console.error(`❌ Слова "${targetWord}" няма ў слоўніку.`);
    return;
  }

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  const guesses = [];

  const calculateRankAndSim = (tIdx, gIdx) => {
    const targetOffset = tIdx * dims;
    const guessOffset = gIdx * dims;
    
    // Pre-calculate target norm
    let tDotT = 0;
    for (let j = 0; j < dims; j++) {
      const v = vectors[targetOffset + j];
      tDotT += v * v;
    }
    const targetNorm = Math.sqrt(tDotT);

    const scores = new Float32Array(words.length);
    for (let i = 0; i < words.length; i++) {
      let dot = 0;
      let normSq = 0;
      const offset = i * dims;
      for (let j = 0; j < dims; j++) {
        const v = vectors[offset + j];
        const tv = vectors[targetOffset + j];
        dot += v * tv;
        normSq += v * v;
      }
      const norm = Math.sqrt(normSq);
      if (norm === 0 || targetNorm === 0) scores[i] = -1;
      else scores[i] = dot / (norm * targetNorm);
    }

    const targetScore = scores[gIdx];
    let rank = 1;
    for (let i = 0; i < scores.length; i++) {
      if (scores[i] > targetScore + 0.000001) rank++;
    }
    return { rank, similarity: targetScore };
  };

  const draw = () => {
    process.stdout.write("\x1Bc");
    console.log("==========================================");
    console.log(`🎯  ПОБАЧ (CLI) | Мадэль: Gemini ${dims}D`);
    console.log("==========================================");

    const displayWord = guesses.some((g) => g.word === targetWord)
      ? targetWord.toUpperCase()
      : "*".repeat(targetWord.length);

    console.log(`Загаданае слова: ${displayWord}`);
    console.log(`Слоў у базе: ${words.length}`);
    console.log(`Вымярэнняў: ${dims} (Int8, PCA compressed)`);
    console.log("------------------------------------------");
    console.log(`${"Слова".padEnd(20)} | ${"Ранг".padEnd(8)} | ${"Падабенства"}`);
    console.log("------------------------------------------");

    guesses.forEach((g) => {
      let status = "[ ] ";
      if (g.rank === 1) status = "[*] ";
      else if (g.rank <= 100) status = "[!]";
      else if (g.rank <= 1000) status = "[+]";

      const simPercent = (g.similarity * 100).toFixed(1) + "%" ;
      console.log(`${status}${g.word.padEnd(16)} | ${g.rank.toString().padEnd(8)} | ${simPercent}`);
    });
    console.log("------------------------------------------");
  };

  const ask = () => {
    rl.question("👉 Ваша слова: ", (input) => {
      const word = normalizeWord(input);
      if (word === "exit") {
        rl.close();
        return;
      }
      if (!word) {
        ask();
        return;
      }

      const guessIdx = words.indexOf(word);
      if (guessIdx === -1) {
        console.log("🤔 Не ведаю такога слова.");
        ask();
        return;
      }

      const { rank, similarity } = calculateRankAndSim(targetIdx, guessIdx);
      if (!guesses.some((g) => g.word === word)) {
        guesses.push({ word, rank, similarity });
        guesses.sort((a, b) => a.rank - b.rank);
      }

      draw();

      if (word === targetWord) {
        console.log("\n🎉 ПЕРАМОГА! Вы адгадалі слова!");
        rl.close();
      } else {
        ask();
      }
    });
  };

  draw();
  ask();
}

main();
