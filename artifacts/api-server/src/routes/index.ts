import { Router, type IRouter } from "express";
import healthRouter from "./health";
import observeRouter from "./observe";
import observationsRouter from "./observations";

const router: IRouter = Router();

router.use(healthRouter);
router.use(observeRouter);
router.use(observationsRouter);

export default router;
