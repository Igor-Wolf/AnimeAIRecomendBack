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
import * as numpy from "numpy-parser";
import { env, pipeline } from "@xenova/transformers";

// --- CONFIGURAÇÃO ENXUTA (LITE/WASM) ---
const root = process.cwd();

// Define a raiz de busca para os modelos
env.localModelPath = path.join(root, "src", "data"); 
env.allowLocalModels = true;
env.allowRemoteModels = false;

// Força o uso de WebAssembly para manter o pacote leve (sem binários nativos)
env.backends.onnx.wasm.numThreads = 1; 

let extractor: any = null;
let mapeamento: any = null;
let npyBase: any = null;

/**
 * Repositório de recomendação utilizando IA com motor ONNX (WASM)
 */
export const recomendation2Repository = async (perguntaUsuario: string, topN = 4) => {
  
  // 1. INICIALIZAÇÃO ÚNICA (Singleton Pattern)
  if (!extractor) {
    try {
      console.log("🚀 Inicializando Extrator de Características (WASM)...");

      // pipeline('feature-extraction', 'NOME_DA_PASTA_DENTRO_DE_LOCALMODELPATH')
      extractor = await pipeline("feature-extraction", "modelo_onnx", {
        model_file_name: "model_quantized", // Busca por onnx/model_quantized.onnx
        quantized: true,
      });

      // Carregamento da base de dados local
      const jsonPath = path.join(root, "src", "data", "mapeamento.json");
      const npyPath = path.join(root, "src", "data", "vetores_inteligentes.npy");

      mapeamento = JSON.parse(fs.readFileSync(jsonPath, "utf-8"));
      
      const bufferNpy = fs.readFileSync(npyPath);
      // Parsing do arquivo .npy para acesso aos vetores
      npyBase = numpy.fromArrayBuffer(
        bufferNpy.buffer.slice(bufferNpy.byteOffset, bufferNpy.byteOffset + bufferNpy.byteLength)
      );
      
      console.log("✅ Motor de recomendação e base de dados carregados!");
    } catch (err: any) {
      console.error("❌ Erro na inicialização do repositório:", err.message);
      throw err;
    }
  }

  // 2. PROCESSAMENTO DA ENTRADA (Tokenização + Inferência + Mean Pooling)
  // O pipeline já devolve o vetor pronto e normalizado
  const output = await extractor(perguntaUsuario, { 
    pooling: "mean", 
    normalize: true 
  });
  
  const vetorBuscaNorm = Array.from(output.data) as number[];

  // 3. CÁLCULO DE SIMILARIDADE DE COSSENO
  const [rows, cols] = npyBase.shape;
  const scores: { idx: number; score: number }[] = [];
  const buscaLimpa = perguntaUsuario.trim().toLowerCase();

  for (let i = 0; i < rows; i++) {
    // Evita recomendar o próprio item que o usuário pesquisou
    if (mapeamento[i].titulo.toLowerCase().trim() === buscaLimpa) continue;

    const vBase = npyBase.data.slice(i * cols, (i + 1) * cols);
    let dotProduct = 0;
    
    // Como ambos os vetores estão normalizados (L2), Dot Product = Similaridade de Cosseno
    for (let j = 0; j < cols; j++) {
      dotProduct += vetorBuscaNorm[j] * vBase[j];
    }
    
    scores.push({ idx: i, score: dotProduct });
  }

  // 4. ORDENAÇÃO E RETORNO
  return scores
    .sort((a, b) => b.score - a.score) // Do maior score para o menor
    .slice(0, topN)
    .map(item => ({
      titulo: mapeamento[item.idx].titulo,
      similaridade: `${(item.score * 100).toFixed(2)}%`,
      img: mapeamento[item.idx].img 
      
    }));
};