import fs from "fs";
import path from "path";
import * as numpy from "numpy-parser";

export const recomendation1Repository = (
  tituloOuTexto: string,
  n = 5,
  buscarPorDescricao = false,
): any[] => {
  
  const root = process.cwd();
  let jsonPath = path.join(root, "data", "mapeamento.json");
  let npyPath = path.join(root, "data", "vetores_inteligentes.npy");

  if (!fs.existsSync(jsonPath)) {
    jsonPath = path.join(root, "src", "data", "mapeamento.json");
    npyPath = path.join(root, "src", "data", "vetores_inteligentes.npy");
  }

  const filmes: any[] = JSON.parse(fs.readFileSync(jsonPath, "utf-8"));
  const buffer = fs.readFileSync(npyPath);
  const npy = numpy.fromArrayBuffer(
    buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength)
  );

  const [rows, cols] = npy.shape; // rows = 45, cols = 384
  const termoBusca = tituloOuTexto.trim().toLowerCase();

  const idx = filmes.findIndex((f) => 
    buscarPorDescricao 
      ? f.sinopse?.toLowerCase().includes(termoBusca)
      : f.titulo?.trim().toLowerCase() === termoBusca
  );

  if (idx === -1) return [];

  // 1. Extrair o vetor do filme alvo (o filme que o usuário digitou)
  const vetorAlvo = npy.data.slice(idx * cols, (idx + 1) * cols);

  const scores: [number, number][] = [];

  // 2. Calcular a Similaridade de Cosseno com todos os outros filmes
  for (let i = 0; i < rows; i++) {
    if (i === idx) continue; // Pula o próprio filme

    const vetorComparado = npy.data.slice(i * cols, (i + 1) * cols);
    
    // Cálculo do Produto Escalar e Magnitudes (Cosine Similarity)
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

  // 3. Ordenar e retornar
  return scores
    .sort((a, b) => b[1] - a[1])
    .slice(0, n)
    .map(([i, score]) => {
      const f = filmes[i];
      return {
        titulo: f.titulo || "N/A",
        url : f.img,
        similaridade: Number(score.toFixed(2)),
      };
    });
};
import fs from "fs";
import path from "path";
import * as ort from "onnxruntime-node";
import * as numpy from "numpy-parser";

// Cache para os recursos
let session: ort.InferenceSession | null = null;
let tokenizer: any = null;
let transformersLib: any = null;

export const recomendation2Repository = async (
  perguntaUsuario: string,
  topN = 4
): Promise<any[]> => {
  
  // 1. CARREGAMENTO DINÂMICO DA LIB (Resolve ERR_REQUIRE_ESM)
  if (!transformersLib) {
    // Usamos o import() dinâmico para lidar com pacotes ESM
    transformersLib = await import("@xenova/transformers");
    transformersLib.env.allowLocalModels = true;
    transformersLib.env.remoteModels = false;
  }

  // 2. CAMINHOS (Usando process.cwd() para evitar o erro do import.meta no build)
  const root = process.cwd();
  // Se 'data' está dentro de 'src', o caminho na execução (dist) deve ser ajustado:
  const modelDir = path.join(root, "src", "data", "modelo_onnx");
  const onnxPath = path.join(modelDir, "model_quantized.onnx"); 
  const jsonPath = path.join(root, "src", "data", "mapeamento.json");
  const npyPath = path.join(root, "src", "data", "vetores_inteligentes.npy");

  // 3. INICIALIZAÇÃO DO MODELO
  if (!session || !tokenizer) {
    try {
      const tokenizerJsonPath = path.join(modelDir, "tokenizer.json");
      const tokenizerConfigPath = path.join(modelDir, "tokenizer_config.json");

      if (!fs.existsSync(tokenizerJsonPath)) {
        throw new Error(`Arquivo não encontrado: ${tokenizerJsonPath}`);
      }

      const tokenizerJSON = JSON.parse(fs.readFileSync(tokenizerJsonPath, "utf-8"));
      const tokenizerConfig = JSON.parse(fs.readFileSync(tokenizerConfigPath, "utf-8"));

      // Instancia o tokenizer da lib carregada dinamicamente
      tokenizer = new transformersLib.PreTrainedTokenizer(tokenizerJSON, tokenizerConfig);
      session = await ort.InferenceSession.create(onnxPath);
      
      console.log("✅ Motor ONNX carregado com sucesso!");
    } catch (err: any) {
      console.error("❌ Erro na carga:", err.message);
      throw err;
    }
  }

  // 4. PROCESSAMENTO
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
      return_tensors: "pt",
    });

    const modelInputs: any = {};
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

    // MEAN POOLING
    const [batch, seqLen, dim] = tokenEmbeddings.dims;
    const embsData = tokenEmbeddings.data as Float32Array;
    const maskData = encoded.attention_mask.data as BigUint64Array;

    let sumEmbeddings = new Float32Array(dim).fill(0);
    let sumMask = 0;

    for (let i = 0; i < seqLen; i++) {
      // Usando Number() para evitar erro de BigInt literal no build ES2015
      if (Number(maskData[i]) === 1) {
        sumMask++;
        for (let d = 0; d < dim; d++) {
          sumEmbeddings[d] += embsData[i * dim + d];
        }
      }
    }

    const meanEmbedding = sumEmbeddings.map(v => v / (sumMask || 1e-9));
    const magnitude = Math.sqrt(meanEmbedding.reduce((a, b) => a + b * b, 0));
    const vetorBuscaNorm = meanEmbedding.map(v => v / (magnitude || 1e-9));

    // SIMILARIDADE
    const nomeBuscaLimpo = perguntaUsuario.trim().toLowerCase();
    const scores: { idx: number; score: number }[] = [];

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

    return scores
      .sort((a, b) => b.score - a.score)
      .slice(0, topN)
      .map(item => ({
        titulo: mapeamento[item.idx].titulo,
        similaridade: `${(item.score * 100).toFixed(2)}%`,
        img: mapeamento[item.idx].img
        
      }));

  } catch (error: any) {
    console.error("❌ Erro no processamento:", error.message);
    throw error;
  }
};