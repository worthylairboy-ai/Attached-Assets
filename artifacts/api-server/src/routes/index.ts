import { Router, type IRouter } from "express";
import healthRouter from "./health";
import observeRouter from "./observe";

const router: IRouter = Router();

router.use(healthRouter);
router.use(observeRouter);

export default router;
