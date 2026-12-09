import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../utils/currency.dart';
import '../../widgets/date_month_slider.dart';
import '../../widgets/feature_ui.dart';

/// Warden: students asking to leave the hostel. Approve only when rent and
/// penalties are paid (the server checks again).
class WardenLeaveRequestsScreen extends StatefulWidget {
  const WardenLeaveRequestsScreen({super.key});

  @override
  State<WardenLeaveRequestsScreen> createState() => _WardenLeaveRequestsScreenState();
}

class _WardenLeaveRequestsScreenState extends State<WardenLeaveRequestsScreen> {
  final _key = GlobalKey<AsyncViewState<List<Map<String, dynamic>>>>();
  // Round 18: date slider for the reviewed history (waiting requests always show).
  DateTime _month = DateTime(DateTime.now().year, DateTime.now().month);
  int? _day;
  DateTime? _created(Map<String, dynamic> r) => DateTime.tryParse('${r['created_at'] ?? ''}')?.toLocal();

  Future<List<Map<String, dynamic>>> _load() async {
    final data = await Api().getJson('/api/staff/leave-requests');
    return Api().listOf(data, 'requests');
  }

  Future<void> _review(Map<String, dynamic> r, String decision) async {
    final note = TextEditingController();
    final ok = await showDialog<bool>(
      context: context,
      builder: (d) => AlertDialog(
        title: Text(decision == 'approved' ? 'Approve leave?' : 'Reject leave?'),
        content: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text(decision == 'approved'
              ? '${r['student_name']} will leave ${r['hostel_name']}. Their bed becomes free and their student portal for this hostel closes.'
              : '${r['student_name']} stays in the hostel.'),
          const SizedBox(height: 10),
          TextField(controller: note, maxLines: 2, decoration: InputDecoration(labelText: decision == 'approved' ? 'Note (optional)' : 'Reason')),
        ]),
        actions: [
          TextButton(onPressed: () => Navigator.pop(d, false), child: const Text('Cancel')),
          ElevatedButton(onPressed: () => Navigator.pop(d, true), child: Text(decision == 'approved' ? 'Approve' : 'Reject')),
        ],
      ),
    );
    final text = note.text.trim();
    note.dispose();
    if (ok != true || !mounted) return;
    final done = await runAction(context, () => Api().postJson('/api/warden/leave-requests/${r['id']}/review', {'decision': decision, 'note': text}),
        success: decision == 'approved' ? 'Leave approved' : 'Leave rejected');
    if (done) _key.currentState?.reload();
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Leave requests',
      body: AsyncView<List<Map<String, dynamic>>>(
        key: _key,
        loader: _load,
        builder: (context, rows, reload) {
          if (rows.isEmpty) {
            return const EmptyState(icon: Icons.logout_rounded, title: 'No leave requests', message: 'Requests from residents who want to leave the hostel appear here.');
          }
          // 10.37: waiting requests first, then the reviewed history.
          final pending = rows.where((r) => r['status'] == 'pending').toList();
          final reviewed = rows
              .where((r) => r['status'] != 'pending')
              .where((r) => DateMonthSlider.matches(_created(r), _month, _day))
              .toList();
          return ListView(padding: const EdgeInsets.fromLTRB(16, 8, 16, 24), children: [
            DateMonthSlider(
              month: _month,
              day: _day,
              helpText: 'Choose a request date',
              markedDays: {
                for (final r in rows)
                  if (DateMonthSlider.matches(_created(r), _month, null)) _created(r)!.day,
              },
              onChanged: (month, day) => setState(() {
                _month = month;
                _day = day;
              }),
            ),
            const SizedBox(height: 12),
            SectionTitle('Waiting for you (${pending.length})'),
            if (pending.isEmpty)
              Padding(
                padding: const EdgeInsets.only(bottom: 12),
                child: Text('No requests are waiting.', style: GoogleFonts.dmSans(color: FX.sub, fontSize: 14)),
              ),
            ...pending.map(_card),
            const SizedBox(height: 8),
            SectionTitle('Reviewed (${reviewed.length})'),
            if (reviewed.isEmpty)
              Text('No reviewed requests on the chosen date.', style: GoogleFonts.dmSans(color: FX.sub, fontSize: 14)),
            ...reviewed.map(_card),
          ]);
        },
      ),
    );
  }

  Widget _card(Map<String, dynamic> r) {
    final dues = r['dues'] is Map ? Map<String, dynamic>.from(r['dues'] as Map) : null;
    final pending = r['status'] == 'pending';
    final clear = dues?['clear'] == true;
    final statusColor = switch (r['status']?.toString()) { 'approved' => FX.ok, 'rejected' => FX.danger, _ => FX.warn };
    Widget info(IconData icon, String text) => Padding(
          padding: const EdgeInsets.only(top: 6),
          child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Icon(icon, size: 17, color: FX.accent),
            const SizedBox(width: 8),
            Expanded(child: Text(text, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 14, height: 1.35))),
          ]),
        );
    final created = DateTime.tryParse('${r['created_at'] ?? ''}')?.toLocal();
    return Padding(
      padding: const EdgeInsets.only(bottom: 12),
      child: FeatureCard(
        padding: const EdgeInsets.all(16),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Row(children: [
            CircleAvatar(radius: 20, backgroundColor: FX.surface, child: Text('${r['student_name'] ?? '?'}'.characters.first.toUpperCase(), style: GoogleFonts.dmSans(color: FX.accent, fontWeight: FontWeight.w800))),
            const SizedBox(width: 12),
            Expanded(
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text('${r['student_name']}', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 17, fontWeight: FontWeight.w800)),
                Text('Room ${r['room_number'] ?? '-'} · Bed ${r['bed_number'] ?? '-'}', style: GoogleFonts.dmSans(color: FX.sub, fontSize: 13)),
              ]),
            ),
            StatusChip(_status(r['status']), color: statusColor),
          ]),
          const SizedBox(height: 8),
          info(Icons.notes_rounded, 'Reason: ${r['reason'] ?? '-'}'),
          if (created != null) info(Icons.event_outlined, 'Requested: ${fmtDate(created, time: true)}'),
          if (r['reviewed_at'] != null) info(Icons.event_available_outlined, 'Reviewed: ${fmtDate(r['reviewed_at'], time: true)}'),
          if (r['review_note'] != null && '${r['review_note']}'.isNotEmpty) info(Icons.comment_outlined, 'Your note: ${r['review_note']}'),
          if (dues != null) ...[
            const SizedBox(height: 12),
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: clear ? FX.okTint : FX.warnTint,
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: (clear ? FX.ok : FX.warn).withOpacity(.5)),
              ),
              child: clear
                  ? Row(children: [
                      const Icon(Icons.verified_rounded, color: FX.ok, size: 19),
                      const SizedBox(width: 8),
                      Expanded(child: Text('Dues are clear — rent and penalties paid', softWrap: true, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w700, height: 1.3))),
                    ])
                  : Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Text('Unpaid dues', style: GoogleFonts.dmSans(color: FX.warn, fontSize: 14, fontWeight: FontWeight.w800)),
                      const SizedBox(height: 6),
                      _duesRow('Rent', '${dues['unpaid_rent_count']} unpaid', formatPkr(dues['unpaid_rent_amount'])),
                      _duesRow('Penalties', '${dues['unpaid_penalty_count']} unpaid', formatPkr(dues['unpaid_penalty_amount'])),
                      const SizedBox(height: 4),
                      Text('The resident must pay these before you can approve.', style: GoogleFonts.dmSans(color: FX.sub, fontSize: 12.5)),
                    ]),
            ),
          ],
          if (pending) ...[
            const SizedBox(height: 14),
            Row(mainAxisAlignment: MainAxisAlignment.end, children: [
              OutlinedButton(
                style: OutlinedButton.styleFrom(foregroundColor: FX.danger, side: BorderSide(color: FX.danger.withOpacity(.6)), minimumSize: const Size(120, 44)),
                onPressed: () => _review(r, 'rejected'),
                child: const Text('Reject'),
              ),
              const SizedBox(width: 10),
              FilledButton(
                style: FilledButton.styleFrom(backgroundColor: FX.button, minimumSize: const Size(150, 44)),
                onPressed: clear ? () => _review(r, 'approved') : null,
                child: Text(clear ? 'Approve leave' : 'Dues not clear'),
              ),
            ]),
          ],
        ]),
      ),
    );
  }

  Widget _duesRow(String label, String count, String amount) => Padding(
        padding: const EdgeInsets.symmetric(vertical: 2),
        child: Row(children: [
          SizedBox(width: 90, child: Text(label, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 14))),
          Expanded(child: Text(count, style: GoogleFonts.dmSans(color: FX.sub, fontSize: 14))),
          Text(amount, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 14, fontWeight: FontWeight.w800)),
        ]),
      );

  String _status(dynamic s) => switch (s?.toString()) {
        'pending' => 'Waiting for you',
        'approved' => 'Approved',
        'rejected' => 'Rejected',
        _ => '${s ?? ''}',
      };
}
