function inferLegacySector(city, address) {
  if (String(city || '').trim().toLowerCase() !== 'islamabad') return null;
  // Only recover an unambiguous sector-only address, never guess from a street.
  const match = /^\s*([A-I])\s*-\s*(\d{1,2})(?:\s*\/\s*[1-4])?\s*$/i.exec(String(address || ''));
  return match ? `${match[1].toUpperCase()}-${Number(match[2])}` : null;
}
function registrationArea(body) {
  const area = String(body.area || '').trim();
  if (area.length > 100) throw new Error('Area / sector must be 100 characters or fewer.');
  return area || inferLegacySector(body.city, body.address);
}
module.exports={inferLegacySector,registrationArea};
