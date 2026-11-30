import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';

num? hostelPrice(Map<String, dynamic> h) {
  final candidates = [h['display_price'], h['min_room_rent'], h['single_room_price'], h['double_room_price'], h['dorm_room_price']]
      .map(asDouble)
      .whereType<double>()
      .where((p) => p > 0)
      .toList();
  if (candidates.isEmpty) return null;
  candidates.sort();
  return candidates.first;
}

String priceLabel(Map<String, dynamic> h) {
  final p = hostelPrice(h);
  if (p == null) return 'Price on request';
  final text = p.round().toString().replaceAllMapped(RegExp(r'(\d)(?=(\d{3})+$)'), (m) => '${m[1]},');
  return 'PKR $text/mo';
}

/// Match % badge for UC5.
class MatchBadge extends StatelessWidget {
  final int percent;
  final VoidCallback? onTap;
  const MatchBadge(this.percent, {super.key, this.onTap});

  @override
  Widget build(BuildContext context) {
    final color = percent >= 75 ? FX.ok : (percent >= 55 ? FX.accent : FX.warn);
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(20),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
        decoration: BoxDecoration(color: color, borderRadius: BorderRadius.circular(20)),
        child: Row(mainAxisSize: MainAxisSize.min, children: [
          const Icon(Icons.auto_awesome_rounded, color: Colors.white, size: 13),
          const SizedBox(width: 4),
          Text('$percent% match', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 11.5, fontWeight: FontWeight.w800)),
        ]),
      ),
    );
  }
}

/// "Why recommended?" sheet showing the AI match breakdown (UC5 / UC9).
Future<void> showWhyRecommended(BuildContext context, Map<String, dynamic> hostel, Map<String, dynamic>? score) {
  return showModalBottomSheet(
    context: context,
    isScrollControlled: true,
    backgroundColor: FX.sheet,
    shape: const RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(24))),
    builder: (ctx) => DraggableScrollableSheet(
      expand: false,
      initialChildSize: 0.6,
      maxChildSize: 0.9,
      builder: (ctx, controller) => ListView(
        controller: controller,
        padding: const EdgeInsets.all(20),
        children: [
          Center(child: Container(width: 40, height: 4, decoration: BoxDecoration(color: FX.border, borderRadius: BorderRadius.circular(4)))),
          const SizedBox(height: 14),
          Text('Why recommended?', style: GoogleFonts.dmSans(fontSize: 19, fontWeight: FontWeight.w800)),
          Text(hostel['name']?.toString() ?? '', style: GoogleFonts.dmSans(color: FX.sub)),
          const SizedBox(height: 12),
          if (score == null)
            const Text('Match details are not available yet. Complete your profile (university, budget) for personalised matches.')
          else ...[
            AiMatchBreakdown(score: score),
          ],
        ],
      ),
    ),
  );
}

class AiMatchBreakdown extends StatelessWidget {
  final Map<String, dynamic> score;
  const AiMatchBreakdown({super.key, required this.score});

  @override
  Widget build(BuildContext context) {
    final percent = asInt(score['match_percent']) ?? 0;
    final factors = Api().listOf(score['factors']);
    final warnings = (score['warnings'] is List) ? (score['warnings'] as List).map((e) => e.toString()).toList() : <String>[];
    return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      Row(children: [
        MatchBadge(percent),
        const SizedBox(width: 10),
        Expanded(child: Text(score['summary']?.toString() ?? '', style: GoogleFonts.dmSans(fontSize: 12.5, color: FX.sub))),
      ]),
      for (final w in warnings)
        Padding(
          padding: const EdgeInsets.only(top: 8),
          child: Row(children: [
            Icon(Icons.warning_amber_rounded, color: FX.danger, size: 18),
            const SizedBox(width: 6),
            Expanded(child: Text(w, style: GoogleFonts.dmSans(color: FX.danger, fontWeight: FontWeight.w600))),
          ]),
        ),
      const SizedBox(height: 10),
      ...factors.map((f) {
        final max = asDouble(f['max']) ?? 1;
        final pts = (asDouble(f['points']) ?? 0).clamp(0, max);
        return Padding(
          padding: const EdgeInsets.symmetric(vertical: 5),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Row(children: [
              Expanded(child: Text(f['label']?.toString() ?? '', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700, fontSize: 13))),
              Text('${pts.round()}/${max.round()}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
            ]),
            const SizedBox(height: 4),
            LinearProgressIndicator(value: pts / max, minHeight: 6, color: FX.accent, backgroundColor: FX.surface, borderRadius: BorderRadius.circular(6)),
            const SizedBox(height: 2),
            Text(f['detail']?.toString() ?? '', style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
          ]),
        );
      }),
      const SizedBox(height: 6),
      Text('Scores come from your profile (budget, university, food) and the hostel\'s price, location, reviews and amenities.',
          style: GoogleFonts.dmSans(fontSize: 11.5, color: FX.muted)),
    ]);
  }
}

/// Result card used by search, favourites and similar hostels.
class HostelResultCard extends StatelessWidget {
  final Map<String, dynamic> hostel;
  final Map<String, dynamic>? score;
  final bool isFavourite;
  final bool selectedForCompare;
  final VoidCallback onOpen;
  final VoidCallback? onToggleFavourite;
  final ValueChanged<bool>? onCompareChanged;
  final Widget? footer;
  const HostelResultCard({
    super.key,
    required this.hostel,
    required this.onOpen,
    this.score,
    this.isFavourite = false,
    this.selectedForCompare = false,
    this.onToggleFavourite,
    this.onCompareChanged,
    this.footer,
  });

  @override
  Widget build(BuildContext context) {
    final photos = mediaUrls(hostel['media']);
    final rating = asDouble(hostel['average_rating']);
    final distance = asDouble(hostel['distance_km']);
    final percent = asInt(score?['match_percent']);
    return FeatureCard(
      onTap: onOpen,
      padding: EdgeInsets.zero,
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Stack(children: [
          NetworkPhoto(photos.isEmpty ? null : photos.first, height: 150, width: double.infinity, borderRadius: const BorderRadius.vertical(top: Radius.circular(18))),
          if (percent != null) Positioned(left: 10, top: 10, child: MatchBadge(percent, onTap: () => showWhyRecommended(context, hostel, score))),
          if (onToggleFavourite != null)
            Positioned(
              right: 8,
              top: 8,
              child: Material(
                color: Colors.white,
                shape: const CircleBorder(),
                child: IconButton(
                  tooltip: isFavourite ? 'Remove from favourites' : 'Save to favourites',
                  onPressed: onToggleFavourite,
                  icon: Icon(isFavourite ? Icons.favorite_rounded : Icons.favorite_border_rounded, color: isFavourite ? Colors.redAccent : FX.sub),
                ),
              ),
            ),
        ]),
        Padding(
          padding: const EdgeInsets.fromLTRB(14, 12, 14, 8),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Row(children: [
              Expanded(child: Text(hostel['name']?.toString() ?? 'Hostel', style: GoogleFonts.dmSans(fontSize: 16, fontWeight: FontWeight.w800))),
              if (rating != null) ...[
                const Icon(Icons.star_rounded, color: FX.warn, size: 18),
                Text(rating.toStringAsFixed(1), style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
              ],
            ]),
            const SizedBox(height: 2),
            Text(
              [hostel['hostel_type'], hostel['area'], hostel['city']].where((e) => e != null && e.toString().isNotEmpty).join(' • '),
              style: GoogleFonts.dmSans(fontSize: 12.5, color: FX.sub),
            ),
            const SizedBox(height: 8),
            Row(children: [
              Text(priceLabel(hostel), style: GoogleFonts.dmSans(fontSize: 14, fontWeight: FontWeight.w800, color: FX.accent)),
              const Spacer(),
              if (distance != null)
                Row(children: [
                  const Icon(Icons.near_me_outlined, size: 15, color: FX.muted),
                  Text(' ${distance.toStringAsFixed(1)} km', style: GoogleFonts.dmSans(fontSize: 12.5, color: FX.sub)),
                ]),
            ]),
            if (percent != null)
              TextButton.icon(
                style: TextButton.styleFrom(padding: EdgeInsets.zero, visualDensity: VisualDensity.compact),
                onPressed: () => showWhyRecommended(context, hostel, score),
                icon: const Icon(Icons.help_outline_rounded, size: 16),
                label: const Text('Why recommended?'),
              ),
            if (onCompareChanged != null)
              Row(children: [
                SizedBox(
                  height: 30,
                  child: Checkbox(value: selectedForCompare, activeColor: FX.accent, onChanged: (v) => onCompareChanged!(v ?? false)),
                ),
                Text('Compare', style: GoogleFonts.dmSans(fontSize: 12.5)),
              ]),
            if (footer != null) footer!,
          ]),
        ),
      ]),
    );
  }
}

/// Keeps the student's favourite hostel ids in sync with the backend (UC8).
class FavouriteStore {
  FavouriteStore._();
  static final instance = FavouriteStore._();
  final Map<int, int> _favoriteIdByHostel = {};
  bool _loaded = false;

  bool isFavourite(int hostelId) => _favoriteIdByHostel.containsKey(hostelId);

  Future<void> load({bool force = false}) async {
    if (_loaded && !force) return;
    final rows = await Api().getFavourites();
    _favoriteIdByHostel
      ..clear()
      ..addEntries(rows.whereType<Map>().map((r) => MapEntry(asInt(r['hostel_id']) ?? 0, asInt(r['favorite_id']) ?? 0)));
    _loaded = true;
  }

  /// Returns the new favourite state.
  Future<bool> toggle(int hostelId) async {
    if (isFavourite(hostelId)) {
      await Api().removeFavourite(hostelId);
      _favoriteIdByHostel.remove(hostelId);
      return false;
    }
    final result = await Api().addFavourite(hostelId);
    final fav = result['favorite'];
    _favoriteIdByHostel[hostelId] = fav is Map ? (asInt(fav['id']) ?? 0) : 0;
    Api().logInteraction(hostelId, 'favorite');
    return true;
  }
}
