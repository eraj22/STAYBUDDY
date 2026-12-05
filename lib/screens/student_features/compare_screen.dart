import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import '../../widgets/web_centered.dart';
import '../hostel_detail_screen.dart';
import 'hostel_card.dart';

/// UC10: side-by-side comparison of 2-3 hostels with a Book Now action.
class CompareScreen extends StatelessWidget {
  final List<int> hostelIds;
  const CompareScreen({super.key, required this.hostelIds});

  Future<(List<Map<String, dynamic>>, Map<int, Map<String, dynamic>>)> _load() async {
    final api = Api();
    final rows = await api.compareHostels(hostelIds);
    Map<int, Map<String, dynamic>> scores = {};
    try {
      scores = await api.matchScores(hostelIds);
    } catch (_) {}
    for (final id in hostelIds) {
      api.logInteraction(id, 'compare');
    }
    return (rows, scores);
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Compare hostels',
      webMaxWidth: WebCentered.dashboard,
      body: AsyncView<(List<Map<String, dynamic>>, Map<int, Map<String, dynamic>>)>(
        loader: _load,
        builder: (context, data, reload) {
          final (hostels, scores) = data;
          if (hostels.length < 2) return const EmptyState(icon: Icons.compare_arrows_rounded, title: 'Select at least two hostels');
          String amen(Map<String, dynamic> h) => (h['amenities'] is List) ? (h['amenities'] as List).map(titleCase).join(', ') : '—';
          final rows = <(String, String Function(Map<String, dynamic>))>[
            ('AI match', (h) => '${scores[asInt(h['id'])]?['match_percent'] ?? '—'}%'),
            ('Type', (h) => titleCase(h['hostel_type'])),
            ('Area', (h) => '${h['area'] ?? '—'}, ${h['city'] ?? ''}'),
            ('Near', (h) => '${h['university'] ?? '—'}'),
            ('Single room', (h) => h['single_room_price'] == null ? '—' : 'PKR ${h['single_room_price']}'),
            ('Shared room', (h) => h['double_room_price'] == null ? '—' : 'PKR ${h['double_room_price']}'),
            ('Dorm', (h) => h['dorm_room_price'] == null ? '—' : 'PKR ${h['dorm_room_price']}'),
            ('Rating', (h) => h['average_rating'] == null ? 'No reviews' : '${asDouble(h['average_rating'])!.toStringAsFixed(1)}★ (${h['review_count']})'),
            ('Beds available', (h) => '${h['available_capacity'] ?? 0} / ${h['total_capacity'] ?? 0}'),
            ('Meals', (h) => h['meal_included'] == true ? 'Included (${h['food_type'] ?? 'mess'})' : 'Not included'),
            ('Internet', (h) => h['internet_speed_mbps'] == null ? '—' : '${h['internet_speed_mbps']} Mbps'),
            ('Curfew', (h) => h['curfew_hour'] == null ? '—' : '${h['curfew_hour']}:00'),
            ('Amenities', amen),
          ];
          // Highlight the cheapest starting price.
          final cheapest = hostels.map(hostelPrice).whereType<num>().fold<num?>(null, (a, b) => a == null || b < a ? b : a);
          // 10.28: columns share the page width (scrolls sideways only when
          // the screen is too narrow), with readable light text.
          return LayoutBuilder(builder: (context, box) {
          const labelWidth = 130.0;
          final available = box.maxWidth - 24;
          final colWidth = ((available - labelWidth) / hostels.length).clamp(170.0, 360.0).toDouble();
          return SingleChildScrollView(
            padding: const EdgeInsets.fromLTRB(12, 0, 12, 24),
            child: SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: DefaultTextStyle.merge(
                style: GoogleFonts.dmSans(color: Colors.white),
                child: Table(
                  defaultColumnWidth: FixedColumnWidth(colWidth),
                  columnWidths: const {0: FixedColumnWidth(labelWidth)},
                  border: TableBorder.symmetric(inside: BorderSide(color: FX.border)),
                  defaultVerticalAlignment: TableCellVerticalAlignment.middle,
                  children: [
                    TableRow(children: [
                      const SizedBox.shrink(),
                      ...hostels.map((h) {
                        final photos = mediaUrls(h['media']);
                        final isCheapest = hostelPrice(h) != null && hostelPrice(h) == cheapest;
                        return Padding(
                          padding: const EdgeInsets.all(6),
                          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                            NetworkPhoto(photos.isEmpty ? null : photos.first, height: 110, width: colWidth - 12),
                            const SizedBox(height: 6),
                            Text(h['name']?.toString() ?? '', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 15, color: Colors.white)),
                            Text(priceLabel(h), style: GoogleFonts.dmSans(color: FX.accent, fontWeight: FontWeight.w700, fontSize: 13)),
                            if (isCheapest) const StatusChip('Best price', color: FX.ok),
                          ]),
                        );
                      }),
                    ]),
                    ...rows.map((r) => TableRow(
                          decoration: BoxDecoration(color: rows.indexOf(r).isEven ? FX.card : Colors.transparent),
                          children: [
                            Padding(padding: const EdgeInsets.all(10), child: Text(r.$1, style: GoogleFonts.dmSans(fontWeight: FontWeight.w700, fontSize: 14, color: Colors.white))),
                            ...hostels.map((h) => Padding(padding: const EdgeInsets.all(10), child: Text(r.$2(h), style: GoogleFonts.dmSans(fontSize: 14, color: const Color(0xFFD7E7E4))))),
                          ],
                        )),
                    TableRow(children: [
                      const SizedBox.shrink(),
                      ...hostels.map((h) => Padding(
                            padding: const EdgeInsets.all(8),
                            child: FilledButton(
                              style: FilledButton.styleFrom(backgroundColor: FX.button),
                              onPressed: () => Navigator.push(context, MaterialPageRoute(builder: (_) => HostelDetailScreen(id: asInt(h['id'])!, openBooking: true))),
                              child: const Text('Book Now'),
                            ),
                          )),
                    ]),
                  ],
                ),
              ),
            ),
          );
          });
        },
      ),
    );
  }
}
