import { pgTable, serial, integer, real, text, timestamp } from "drizzle-orm/pg-core";
import { createInsertSchema } from "drizzle-zod";
import { z } from "zod/v4";

export const observationsTable = pgTable("observations", {
  id:          serial("id").primaryKey(),
  universe:    integer("universe").notNull(),
  tick:        integer("tick").notNull(),
  formula:     text("formula").notNull().default(""),
  fitness:     real("fitness").notNull().default(0),
  complexity:  real("complexity").notNull().default(0),
  phaseSep:    real("phase_sep").notNull().default(0),
  predScore:   real("pred_score").notNull().default(0),
  homeostasis: real("homeostasis").notNull().default(0),
  agentCount:  integer("agent_count").notNull().default(0),
  laws:        integer("laws").notNull().default(0),
  observation: text("observation").notNull(),
  prediction:  text("prediction"),
  createdAt:   timestamp("created_at").notNull().defaultNow(),
});

export const insertObservationSchema = createInsertSchema(observationsTable).omit({ id: true, createdAt: true });
export type InsertObservation = z.infer<typeof insertObservationSchema>;
export type Observation = typeof observationsTable.$inferSelect;
