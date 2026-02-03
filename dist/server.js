// src/app.ts
import express from "express";
import cors from "cors";

// src/routes.ts
import { Router } from "express";

// src/repositories/recomendation-repository.ts
import fs from "fs";
import path from "path";
import * as ort from "onnxruntime-node";
import * as numpy from "numpy-parser";
var recomendation1Repository = (tituloOuTexto, n = 5, buscarPorDescricao = false) => {
  const root = process.cwd();
  let jsonPath = path.join(root, "data", "mapeamento.json");
  let npyPath = path.join(root, "data", "vetores_inteligentes.npy");
  if (!fs.existsSync(jsonPath)) {
    jsonPath = path.join(root, "src", "data", "mapeamento.json");
    npyPath = path.join(root, "src", "data", "vetores_inteligentes.npy");
  }
  const filmes = JSON.parse(fs.readFileSync(jsonPath, "utf-8"));
  const buffer = fs.readFileSync(npyPath);
  const npy = numpy.fromArrayBuffer(
    buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength)
  );
  const [rows, cols] = npy.shape;
  const termoBusca = tituloOuTexto.trim().toLowerCase();
  const idx = filmes.findIndex(
    (f) => buscarPorDescricao ? f.sinopse?.toLowerCase().includes(termoBusca) : f.titulo?.trim().toLowerCase() === termoBusca
  );
  if (idx === -1) return [];
  const vetorAlvo = npy.data.slice(idx * cols, (idx + 1) * cols);
  const scores = [];
  for (let i = 0; i < rows; i++) {
    if (i === idx) continue;
    const vetorComparado = npy.data.slice(i * cols, (i + 1) * cols);
    let dotProduct = 0;
    let normA = 0;
    let normB = 0;
    for (let j = 0; j < cols; j++) {
      dotProduct += vetorAlvo[j] * vetorComparado[j];
      normA += vetorAlvo[j] ** 2;
      normB += vetorComparado[j] ** 2;
    }
    const similaridade = dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
    scores.push([i, similaridade]);
  }
  return scores.sort((a, b) => b[1] - a[1]).slice(0, n).map(([i, score]) => {
    const f = filmes[i];
    return {
      titulo: f.titulo || "N/A",
      url: f.img,
      similaridade: Number(score.toFixed(2))
    };
  });
};
var session = null;
var tokenizer = null;
var transformersLib = null;
var recomendation2Repository = async (perguntaUsuario, topN = 4) => {
  if (!transformersLib) {
    transformersLib = await import("@xenova/transformers");
    transformersLib.env.allowLocalModels = true;
    transformersLib.env.remoteModels = false;
  }
  const root = process.cwd();
  const modelDir = path.join(root, "src", "data", "modelo_onnx");
  const onnxPath = path.join(modelDir, "model_quantized.onnx");
  const jsonPath = path.join(root, "src", "data", "mapeamento.json");
  const npyPath = path.join(root, "src", "data", "vetores_inteligentes.npy");
  if (!session || !tokenizer) {
    try {
      const tokenizerJsonPath = path.join(modelDir, "tokenizer.json");
      const tokenizerConfigPath = path.join(modelDir, "tokenizer_config.json");
      if (!fs.existsSync(tokenizerJsonPath)) {
        throw new Error(`Arquivo n\xE3o encontrado: ${tokenizerJsonPath}`);
      }
      const tokenizerJSON = JSON.parse(fs.readFileSync(tokenizerJsonPath, "utf-8"));
      const tokenizerConfig = JSON.parse(fs.readFileSync(tokenizerConfigPath, "utf-8"));
      tokenizer = new transformersLib.PreTrainedTokenizer(tokenizerJSON, tokenizerConfig);
      session = await ort.InferenceSession.create(onnxPath);
      console.log("\u2705 Motor ONNX carregado com sucesso!");
    } catch (err) {
      console.error("\u274C Erro na carga:", err.message);
      throw err;
    }
  }
  try {
    const mapeamento = JSON.parse(fs.readFileSync(jsonPath, "utf-8"));
    const bufferNpy = fs.readFileSync(npyPath);
    const npyBase = numpy.fromArrayBuffer(
      bufferNpy.buffer.slice(bufferNpy.byteOffset, bufferNpy.byteOffset + bufferNpy.byteLength)
    );
    const [rows, cols] = npyBase.shape;
    const encoded = await tokenizer(perguntaUsuario, {
      padding: true,
      truncation: true,
      return_tensors: "pt"
    });
    const modelInputs = {};
    for (const name of session.inputNames) {
      if (encoded[name]) {
        modelInputs[name] = new ort.Tensor(
          "int64",
          BigInt64Array.from(encoded[name].data),
          encoded[name].dims
        );
      }
    }
    const output = await session.run(modelInputs);
    const tokenEmbeddings = output[session.outputNames[0]];
    const [batch, seqLen, dim] = tokenEmbeddings.dims;
    const embsData = tokenEmbeddings.data;
    const maskData = encoded.attention_mask.data;
    let sumEmbeddings = new Float32Array(dim).fill(0);
    let sumMask = 0;
    for (let i = 0; i < seqLen; i++) {
      if (Number(maskData[i]) === 1) {
        sumMask++;
        for (let d = 0; d < dim; d++) {
          sumEmbeddings[d] += embsData[i * dim + d];
        }
      }
    }
    const meanEmbedding = sumEmbeddings.map((v) => v / (sumMask || 1e-9));
    const magnitude = Math.sqrt(meanEmbedding.reduce((a, b) => a + b * b, 0));
    const vetorBuscaNorm = meanEmbedding.map((v) => v / (magnitude || 1e-9));
    const nomeBuscaLimpo = perguntaUsuario.trim().toLowerCase();
    const scores = [];
    for (let i = 0; i < rows; i++) {
      const nomeFilmeBase = mapeamento[i].titulo.trim().toLowerCase();
      if (nomeFilmeBase === nomeBuscaLimpo) continue;
      const vetorBase = npyBase.data.slice(i * cols, (i + 1) * cols);
      let dot = 0;
      for (let j = 0; j < cols; j++) {
        dot += vetorBuscaNorm[j] * vetorBase[j];
      }
      scores.push({ idx: i, score: dot });
    }
    return scores.sort((a, b) => b.score - a.score).slice(0, topN).map((item) => ({
      titulo: mapeamento[item.idx].titulo,
      similaridade: `${(item.score * 100).toFixed(2)}%`,
      img: mapeamento[item.idx].img
    }));
  } catch (error) {
    console.error("\u274C Erro no processamento:", error.message);
    throw error;
  }
};

// src/utils/http-helper.ts
var ok = async (data) => {
  return {
    statusCode: 200,
    body: data
  };
};
var noContent = async () => {
  return {
    statusCode: 204,
    body: null
  };
};

// src/services/recomendation-service.ts
var recomendation1Service = async (title) => {
  const database = await recomendation1Repository(title);
  console.log(database);
  if (database) {
    return ok(database);
  } else {
    return noContent();
  }
};
var recomendation2Service = async (title) => {
  const database = await recomendation2Repository(title);
  console.log(database);
  if (database) {
    return ok(database);
  } else {
    return noContent();
  }
};

// src/controllers/recomendation-controller.ts
var recomendation1 = async (req, res) => {
  const title = req.params.title;
  console.log(title);
  const response = await recomendation1Service(title);
  res.status(response.statusCode).json(response.body);
};
var recomendation2 = async (req, res) => {
  const title = req.params.title;
  console.log(title);
  const response = await recomendation2Service(title);
  res.status(response.statusCode).json(response.body);
};

// src/routes.ts
var router = Router();
router.get("/recomendation/1/:title", recomendation1);
router.get("/recomendation/2/:title", recomendation2);
var routes_default = router;

// src/app.ts
function createApp() {
  const app2 = express();
  app2.use(express.json());
  app2.use(cors({
    origin: "*",
    // Permite qualquer origem
    methods: ["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allowedHeaders: ["Content-Type", "Authorization"]
    // Cabeçalhos permitidos
  }));
  app2.use("/api", routes_default);
  return app2;
}
var app_default = createApp;

// src/server.ts
var app = app_default();
var port = process.env.PORT;
app.listen(port, () => {
  console.log(`Server is running at port ${port}`);
});
