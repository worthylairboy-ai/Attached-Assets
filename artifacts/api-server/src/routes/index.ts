import { Router, type IRouter } from "express";
import healthRouter from "./health";
import observeRouter from "./observe";
import observationsRouter from "./observations";
import adminRouter from "./admin";

const router: IRouter = Router();

router.use(healthRouter);
router.use(observeRouter);
router.use(observationsRouter);
router.use(adminRouter);

export default router;
