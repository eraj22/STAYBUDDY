import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';

/// Empty beds from real room/bed/booking data, with a "notify students"
/// action that alerts students who saved the hostel or set availability alerts.
class WardenEmptyBedsView extends StatelessWidget {
  final String hostelName;
  const WardenEmptyBedsView({super.key, this.hostelName = ''});

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Empty beds',
      body: AsyncView<List<Map<String, dynamic>>>(
        loader: () async => (await Api().getWardenEmptyBeds()).whereType<Map>().map((e) => Map<String, dynamic>.from(e)).toList(),
        builder: (context, beds, reload) {
          if (beds.isEmpty) {
            return ListView(children: const [EmptyState(icon: Icons.hotel_rounded, title: 'All beds are occupied', message: 'Free beds appear here automatically when a resident checks out.')]);
          }
          final byRoom = <String, List<Map<String, dynamic>>>{};
          for (final b in beds) {
            byRoom.putIfAbsent('${b['room_id']}', () => []).add(b);
          }
          return ListView(
            padding: const EdgeInsets.all(16),
            children: [
              StatTile(label: 'Free beds${hostelName.isNotEmpty ? ' at $hostelName' : ''}', value: '${beds.length}', icon: Icons.bed_rounded, color: FX.ok),
              ...byRoom.values.map((roomBeds) {
                final r = roomBeds.first;
                return FeatureCard(
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    Row(children: [
                      Expanded(
                        child: Text('Room ${r['room_number']} • ${r['floor_label']}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 15)),
                      ),
                      StatusChip('${roomBeds.length} free', color: FX.ok),
                    ]),
                    Text('${titleCase(r['room_type'])} • capacity ${r['capacity']}${r['monthly_rent'] != null ? ' • PKR ${r['monthly_rent']}/mo' : ''}',
                        style: GoogleFonts.dmSans(fontSize: 12.5, color: FX.sub)),
                    const SizedBox(height: 8),
                    Wrap(spacing: 6, runSpacing: 6, children: roomBeds.map((b) => Chip(avatar: const Icon(Icons.bed_outlined, size: 16), label: Text('${b['bed_number']}'))).toList()),
                    Align(
                      alignment: Alignment.centerRight,
                      child: TextButton.icon(
                        onPressed: () async {
                          try {
                            final result = await Api().notifyEmptyBed(roomId: asInt(r['room_id'])!);
                            if (context.mounted) showSnack(context, 'Notified ${result['notified'] ?? 0} interested student(s).');
                          } catch (e) {
                            if (context.mounted) showSnack(context, errorText(e), error: true);
                          }
                        },
                        icon: const Icon(Icons.campaign_outlined, size: 18),
                        label: const Text('Notify interested students'),
                      ),
                    ),
                  ]),
                );
              }),
            ],
          );
        },
      ),
    );
  }
}
