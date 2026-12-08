import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../theme.dart';
import 'hostel_profile_info.dart';

/// "Details" on a booking: the hostel's details in labelled sections.
Future<void> showHostelDetailsSheet(BuildContext context, {required int hostelId, int? bookingId, String? status}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: AppTheme.card,
    isScrollControlled: true,
    shape: const RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(24))),
    builder: (sheetContext) => SafeArea(
      child: SizedBox(
        height: MediaQuery.of(sheetContext).size.height * .8,
        child: FutureBuilder<dynamic>(
          future: Api().getJson('/api/hostels/$hostelId'),
          builder: (context, snapshot) {
            if (snapshot.hasError) {
              return Center(child: Padding(padding: const EdgeInsets.all(24), child: Text('Could not load hostel details: ${snapshot.error}'.replaceFirst('Exception: ', ''), textAlign: TextAlign.center)));
            }
            if (!snapshot.hasData) return const Center(child: CircularProgressIndicator(color: AppTheme.teal));
            final h = Map<String, dynamic>.from(snapshot.data as Map);
            return _HostelDetails(hostel: h, bookingId: bookingId, status: status);
          },
        ),
      ),
    ),
  );
}

class _HostelDetails extends StatelessWidget {
  const _HostelDetails({required this.hostel, this.bookingId, this.status});
  final Map<String, dynamic> hostel;
  final int? bookingId;
  final String? status;

  String _text(dynamic v) {
    if (v == null) return '';
    final s = v.toString().trim();
    return s == 'null' ? '' : s;
  }

  /// Turns lists, maps of flags and plain strings into a readable list.
  List<String> _items(dynamic v) {
    if (v == null) return const [];
    if (v is List) return v.map(_text).where((e) => e.isNotEmpty).toList();
    if (v is Map) {
      final out = <String>[];
      v.forEach((key, value) {
        if (value == true) {
          out.add(_pretty(key.toString()));
        } else if (value is List) {
          out.addAll(value.map(_text).where((e) => e.isNotEmpty));
        } else if (value is String && value.trim().isNotEmpty && value != 'false') {
          out.add('${_pretty(key.toString())}: $value');
        } else if (value is num) {
          out.add('${_pretty(key.toString())}: $value');
        }
      });
      return out;
    }
    final s = _text(v);
    if (s.isEmpty) return const [];
    return s.split(RegExp(r'[,\n;]')).map((e) => e.trim()).where((e) => e.isNotEmpty).toList();
  }

  String _pretty(String key) {
    final words = key.replaceAll('_', ' ').trim();
    return words.isEmpty ? words : words[0].toUpperCase() + words.substring(1);
  }

  Widget _section(String title, IconData icon, List<Widget> children) {
    if (children.isEmpty) return const SizedBox.shrink();
    return Container(
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(color: AppTheme.bg, borderRadius: BorderRadius.circular(16), border: Border.all(color: AppTheme.border, width: .5)),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [
          Icon(icon, size: 16, color: AppTheme.teal),
          const SizedBox(width: 8),
          Text(title, style: GoogleFonts.dmSans(fontSize: 14, fontWeight: FontWeight.w800, color: AppTheme.textPrimary)),
        ]),
        const SizedBox(height: 10),
        ...children,
      ]),
    );
  }

  Widget _row(String label, String value) => value.isEmpty
      ? const SizedBox.shrink()
      : Padding(
          padding: const EdgeInsets.only(bottom: 7),
          child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
            SizedBox(width: 110, child: Text(label, style: GoogleFonts.dmSans(fontSize: 12, color: AppTheme.textMuted))),
            Expanded(child: Text(value, style: GoogleFonts.dmSans(fontSize: 13, fontWeight: FontWeight.w600, color: AppTheme.textPrimary))),
          ]),
        );

  Widget _chips(List<String> items) => Wrap(
        spacing: 6,
        runSpacing: 6,
        children: items
            .map((e) => Container(
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                  decoration: BoxDecoration(color: AppTheme.teal.withOpacity(.08), borderRadius: BorderRadius.circular(20)),
                  child: Text(e, style: GoogleFonts.dmSans(fontSize: 12, color: AppTheme.teal, fontWeight: FontWeight.w600)),
                ))
            .toList(),
      );

  @override
  Widget build(BuildContext context) {
    final h = hostel;
    final location = [_text(h['address']), _text(h['area']), _text(h['city'])].where((e) => e.isNotEmpty).toSet().join(', ');
    final amenities = {..._items(h['amenities']), ..._items(h['facilities'])}.toList();
    final rules = _items(h['rules']);
    final groups = hostelInfoGroups(h);
    final about = hostelAboutText(h['description']);
    final roomTypes = _items(h['room_types_available']);
    return ListView(padding: const EdgeInsets.fromLTRB(20, 14, 20, 24), children: [
      Center(child: Container(width: 42, height: 4, decoration: BoxDecoration(color: AppTheme.border, borderRadius: BorderRadius.circular(10)))),
      const SizedBox(height: 16),
      Text(_text(h['name']), textAlign: TextAlign.center, style: GoogleFonts.dmSans(fontSize: 22, fontWeight: FontWeight.w700, color: AppTheme.textPrimary)),
      if (_text(h['hostel_type']).isNotEmpty)
        Padding(
          padding: const EdgeInsets.only(top: 4),
          child: Text('${_text(h['hostel_type'])} hostel', textAlign: TextAlign.center, style: GoogleFonts.dmSans(fontSize: 13, color: AppTheme.textMuted)),
        ),
      const SizedBox(height: 16),
      if (bookingId != null)
        _section('Your request', Icons.receipt_long_rounded, [
          _row('Booking ID', '#$bookingId'),
          _row('Status', status ?? ''),
        ]),
      _section('Location & contact', Icons.place_rounded, [
        _row('Address', location),
        _row('Near', _text(h['university'])),
        _row('Phone', _text(h['contact_phone'])),
        _row('Email', _text(h['contact_email'])),
      ]),
      _section('Rooms', Icons.meeting_room_rounded, [
        if (roomTypes.isNotEmpty) _row('Room types', roomTypes.join(', ')),
        _row('Total rooms', _text(h['total_rooms'])),
        _row('Beds free now', _text(h['available_capacity'])),
      ]),
      if (amenities.isNotEmpty) _section('Facilities', Icons.check_circle_outline_rounded, [_chips(amenities)]),
      for (final g in groups) _section(g.title, g.icon, g.rows.map((r) => _row(r.key, r.value)).toList()),
      if (rules.isNotEmpty) _section('Hostel rules', Icons.gavel_rounded, rules.map((e) => _row('•', e)).toList()),
      if (about.isNotEmpty)
        _section('About', Icons.info_outline_rounded, [Text(about, style: GoogleFonts.dmSans(fontSize: 13, height: 1.45, color: AppTheme.textPrimary))]),
    ]);
  }
}
