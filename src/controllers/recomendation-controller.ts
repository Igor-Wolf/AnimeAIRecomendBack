import express, { Request, Response } from "express";
import { recomendation1Service, recomendation2Service } from "../services/recomendation-service";


export const recomendation1 = async (req: Request, res: Response) => {
  const title = req.params.title
  console.log(title)
  const response = await recomendation1Service(title);
  res.status(response.statusCode).json(response.body);
};
export const recomendation2 = async (req: Request, res: Response) => {
  const title = req.params.title
  console.log(title)
  const response = await recomendation2Service(title);
  res.status(response.statusCode).json(response.body);
};