import { Router } from "express"
import { recomendation1, recomendation2 } from "./controllers/recomendation-controller"



const router = Router()

//----------------------------------------------------------------------------------------------------------- USER ACCOUNT

//------------------------------------------------------------------------------------ GET

router.get("/recomendation/1/:title", recomendation1)
router.get("/recomendation/2/:title", recomendation2)



export default router