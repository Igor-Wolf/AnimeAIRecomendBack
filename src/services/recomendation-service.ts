import { recomendation1Repository, recomendation2Repository } from "../repositories/recomendation-repository";
import { noContent, ok } from "../utils/http-helper";








export const recomendation1Service = async (title : string) => {
  const database = await recomendation1Repository(title)
  console.log(database)
  if (database) {
    return ok(database);
  } else {
    return noContent();
  }
};

export const recomendation2Service = async (title : string) => {
  const database = await recomendation2Repository(title)
  console.log(database)
  if (database) {
    return ok(database);
  } else {
    return noContent();
  }
};