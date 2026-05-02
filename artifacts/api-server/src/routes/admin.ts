import { Router } from "express";
import { clerkClient, getAuth } from "@clerk/express";

const router = Router();

// POST /api/admin/claim
// Promotes the signed-in user to admin IF no admin exists yet (first-time setup).
router.post("/admin/claim", async (req, res) => {
  const { userId } = getAuth(req);
  if (!userId) { res.status(401).json({ error: "Not signed in" }); return; }

  const client = clerkClient(req);
  const { data: users } = await client.users.getUserList({ limit: 500 });
  const adminExists = users.some(
    u => (u.publicMetadata as Record<string, unknown>)?.role === "admin",
  );

  if (adminExists) {
    res.status(403).json({ error: "An admin already exists. Contact them to grant you access." });
    return;
  }

  await client.users.updateUserMetadata(userId, { publicMetadata: { role: "admin" } });
  res.json({ ok: true, message: "You are now admin. Please sign out and back in." });
});

// GET /api/admin/users — list all users with their roles (admin only)
router.get("/admin/users", async (req, res) => {
  const { userId } = getAuth(req);
  if (!userId) { res.status(401).json({ error: "Not signed in" }); return; }

  const client = clerkClient(req);

  // Verify caller is admin
  const caller = await client.users.getUser(userId);
  if ((caller.publicMetadata as Record<string, unknown>)?.role !== "admin") {
    res.status(403).json({ error: "Admin only" }); return;
  }

  const { data: users } = await client.users.getUserList({ limit: 500, orderBy: "-created_at" });
  const result = users.map(u => ({
    id:        u.id,
    email:     u.emailAddresses[0]?.emailAddress ?? "",
    firstName: u.firstName,
    lastName:  u.lastName,
    role:      (u.publicMetadata as Record<string, unknown>)?.role as string | null ?? null,
    createdAt: u.createdAt,
  }));

  res.json({ users: result });
});

// POST /api/admin/users/:userId/role — set or revoke role (admin only)
router.post("/admin/users/:targetId/role", async (req, res) => {
  const { userId } = getAuth(req);
  if (!userId) { res.status(401).json({ error: "Not signed in" }); return; }

  const client = clerkClient(req);

  // Verify caller is admin
  const caller = await client.users.getUser(userId);
  if ((caller.publicMetadata as Record<string, unknown>)?.role !== "admin") {
    res.status(403).json({ error: "Admin only" }); return;
  }

  const targetId = req.params["targetId"];
  const { role } = req.body as { role: string | null };

  const newMeta = role ? { role } : {};
  await client.users.updateUserMetadata(targetId, { publicMetadata: newMeta });

  res.json({
    ok: true,
    message: role
      ? `User promoted to ${role}. They must sign out and back in.`
      : "Role revoked. User must sign out and back in.",
  });
});

export default router;
