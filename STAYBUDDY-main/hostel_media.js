// Hostel photos uploaded by owners are stored inside hostels.media as base64
// text. Sending them inside every hostel list made search several megabytes and
// the app only shows photos that have a web address, so students never saw them.
// Lists now carry a short link per photo, and the photo itself is served here.
const crypto = require("node:crypto");

const DATA_URL = /^data:((?:image|video)\/[a-z0-9.+-]+);base64,/i;
const SAFE_TYPES = new Set(["image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif", "video/mp4", "video/webm", "video/quicktime"]);

function publicBaseUrl(req) {
  const configured = String(process.env.PUBLIC_API_URL || "").trim().replace(/\/+$/, "");
  if (configured) return configured;
  const protocol = String(req.headers["x-forwarded-proto"] || req.protocol || "http").split(",")[0].trim();
  return `${protocol}://${req.get("host")}`;
}

function linkedMedia(media, hostelId, baseUrl) {
  if (!Array.isArray(media)) return media;
  return media.map((item, index) => {
    if (!item || typeof item !== "object" || typeof item.data_url !== "string") return item;
    const match = DATA_URL.exec(item.data_url);
    if (!match) return item;
    const { data_url: dataUrl, ...rest } = item;
    // Only images get a "url": the app shows every media url as a picture.
    if (!match[1].toLowerCase().startsWith("image/")) return rest;
    const version = crypto.createHash("sha1").update(dataUrl).digest("hex").slice(0, 12);
    return { ...rest, url: `${baseUrl}/api/hostel-media/${hostelId}/${index}?v=${version}` };
  });
}

// Walks a response and swaps the embedded photos of every hostel in it.
function linkHostelMedia(value, baseUrl, depth = 0) {
  if (depth > 6 || !value || typeof value !== "object" || value instanceof Date || Buffer.isBuffer(value)) return value;
  if (Array.isArray(value)) return value.map((item) => linkHostelMedia(item, baseUrl, depth + 1));
  const hostelId = Number(value.hostel_id ?? value.id);
  const out = {};
  for (const [key, item] of Object.entries(value)) {
    out[key] = key === "media" && Array.isArray(item) && Number.isInteger(hostelId)
      ? linkedMedia(item, hostelId, baseUrl)
      : linkHostelMedia(item, baseUrl, depth + 1);
  }
  return out;
}

function registerHostelMedia({ app, pool }) {
  app.use((req, res, next) => {
    if (!/^\/api\/(hostels|student|favorites|parent|ai)(\/|$)/.test(req.path)) return next();
    const originalJson = res.json.bind(res);
    res.json = (body) => originalJson(linkHostelMedia(body, publicBaseUrl(req)));
    next();
  });

  app.get("/api/hostel-media/:hostelId/:index", async (req, res) => {
    const hostelId = Number(req.params.hostelId), index = Number(req.params.index);
    if (!Number.isInteger(hostelId) || hostelId < 1 || hostelId > 2147483647 || !Number.isInteger(index) || index < 0 || index > 50) {
      return res.status(400).json({ error: "Invalid photo" });
    }
    try {
      const result = await pool.query("SELECT media->$2::int->>'data_url' AS data_url FROM hostels WHERE id=$1", [hostelId, index]);
      const dataUrl = result.rows[0]?.data_url || "";
      const match = DATA_URL.exec(dataUrl);
      if (!match || !SAFE_TYPES.has(match[1].toLowerCase())) return res.status(404).json({ error: "Photo not found" });
      res.set({
        "Content-Type": match[1].toLowerCase(),
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": req.query.v ? "public, max-age=31536000, immutable" : "public, max-age=300",
      });
      res.send(Buffer.from(dataUrl.slice(match[0].length), "base64"));
    } catch (error) {
      console.error("Hostel photo failed:", error.message);
      res.status(500).json({ error: "Photo could not be loaded" });
    }
  });
}

module.exports = { registerHostelMedia, linkHostelMedia };
