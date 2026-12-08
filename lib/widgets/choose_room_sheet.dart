import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../theme.dart';
import '../utils/currency.dart';

/// Inside the hostel's student portal: pick a floor, room and bed.
/// Returns true when a bed was confirmed.
Future<bool> showChooseRoomSheet(BuildContext context, {required int bookingId, required int hostelId}) async {
  final picked = await showModalBottomSheet<bool>(
    context: context,
    isScrollControlled: true,
    backgroundColor: AppTheme.card,
    shape: const RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(24))),
    builder: (sheetContext) => SafeArea(
      child: SizedBox(
        height: MediaQuery.of(sheetContext).size.height * .75,
        child: _ChooseRoom(bookingId: bookingId, hostelId: hostelId),
      ),
    ),
  );
  return picked == true;
}

class _ChooseRoom extends StatefulWidget {
  const _ChooseRoom({required this.bookingId, required this.hostelId});
  final int bookingId;
  final int hostelId;

  @override
  State<_ChooseRoom> createState() => _ChooseRoomState();
}

class _ChooseRoomState extends State<_ChooseRoom> {
  late final Future<List<dynamic>> _rooms = Api().getStudentHostelRooms(widget.hostelId);
  String? _saving;

  Future<void> _confirm(Map<String, dynamic> room, String bed) async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (d) => AlertDialog(
        title: const Text('Confirm this bed?'),
        content: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 420),
          child: Text('${room['floor_label']} · Room ${room['room_number']} · Bed $bed\n${room['room_type']} · ${formatPkr(room['monthly_rent'])}/month', softWrap: true),
        ),
        // Cancel at the bottom-left, Confirm at the bottom-right.
        actionsAlignment: MainAxisAlignment.spaceBetween,
        actionsPadding: const EdgeInsets.fromLTRB(24, 4, 24, 20),
        actions: [
          OutlinedButton(
            style: OutlinedButton.styleFrom(minimumSize: const Size(0, 44), padding: const EdgeInsets.symmetric(horizontal: 20)),
            onPressed: () => Navigator.pop(d, false),
            child: const Text('Cancel', maxLines: 1, softWrap: false),
          ),
          ElevatedButton(
            style: ElevatedButton.styleFrom(minimumSize: const Size(0, 44), padding: const EdgeInsets.symmetric(horizontal: 20)),
            onPressed: () => Navigator.pop(d, true),
            child: const Text('Confirm', maxLines: 1, softWrap: false),
          ),
        ],
      ),
    );
    if (ok != true || !mounted) return;
    setState(() => _saving = '${room['id']}:$bed');
    try {
      await Api().selectStudentBed(bookingId: widget.bookingId, roomId: int.parse('${room['id']}'), bedNumber: bed);
      if (mounted) Navigator.pop(context, true);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Could not confirm the bed: ${e.toString().replaceFirst('Exception: ', '')}')));
      }
    } finally {
      if (mounted) setState(() => _saving = null);
    }
  }

  @override
  Widget build(BuildContext context) {
    return FutureBuilder<List<dynamic>>(
      future: _rooms,
      builder: (context, snapshot) {
        if (snapshot.hasError) return Center(child: Text('Rooms could not be loaded: ${snapshot.error}'));
        if (!snapshot.hasData) return const Center(child: CircularProgressIndicator(color: AppTheme.teal));
        final rooms = snapshot.data!.whereType<Map>().map((r) => Map<String, dynamic>.from(r)).toList();
        return ListView(padding: const EdgeInsets.all(20), children: [
          Text('Choose your room & bed', style: GoogleFonts.dmSans(fontSize: 22, fontWeight: FontWeight.w700)),
          const SizedBox(height: 6),
          Text('Tap a free bed to make it yours.', style: GoogleFonts.dmSans(color: AppTheme.textMuted)),
          const SizedBox(height: 16),
          if (rooms.isEmpty) const Padding(padding: EdgeInsets.all(24), child: Center(child: Text('No free beds right now.'))),
          ...rooms.map((room) {
            final beds = (room['beds'] as List? ?? []).whereType<Map>().map((b) => Map<String, dynamic>.from(b)).where((b) => b['status'] != 'occupied').toList();
            return Card(
              child: Padding(
                padding: const EdgeInsets.all(14),
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Text('${room['floor_label']} · Room ${room['room_number']}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                  const SizedBox(height: 3),
                  Text('${room['room_type']} · ${formatPkr(room['monthly_rent'])}/month', style: GoogleFonts.dmSans(fontSize: 12, color: AppTheme.textMuted)),
                  const SizedBox(height: 10),
                  Wrap(spacing: 8, runSpacing: 8, children: [
                    for (final bed in beds)
                      ActionChip(
                        label: Text(_saving == '${room['id']}:${bed['bed_number']}' ? 'Saving…' : 'Bed ${bed['bed_number']}'),
                        onPressed: _saving != null ? null : () => _confirm(room, '${bed['bed_number']}'),
                      ),
                    if (beds.isEmpty) Text('Full', style: GoogleFonts.dmSans(fontSize: 12, color: AppTheme.textMuted)),
                  ]),
                ]),
              ),
            );
          }),
        ]);
      },
    );
  }
}
