import { Router } from "express";
import { clerkClient, getAuth } from "@clerk/express";

const router = Router();

// POST /api/admin/claim
// Promotes the signed-in user to admin IF no admin exists yet.
router.post("/admin/claim", async (req, res) => {
  const { userId } = getAuth(req);
  if (!userId) {
    res.status(401).json({ error: "Not signed in" });
    return;
  }

  const client = clerkClient(req);

  // Check if any admin already exists
  const { data: users } = await client.users.getUserList({ limit: 500 });
  const adminExists = users.some(
    (u) => (u.publicMetadata as Record<string, unknown>)?.role === "admin",
  );

  if (adminExists) {
    res.status(403).json({ error: "An admin already exists. Contact them to grant you access." });
    return;
  }

  // No admin yet — promote this user
  await client.users.updateUserMetadata(userId, {
    publicMetadata: { role: "admin" },
  });

  res.json({ ok: true, message: "You are now admin. Please sign out and back in." });
});

export default router;
