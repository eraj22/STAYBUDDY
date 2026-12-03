import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../utils/currency.dart';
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
          if (rows.isEmpty) return const Center(child: Text('No leave requests.'));
          return ListView(padding: const EdgeInsets.all(16), children: rows.map((r) {
            final dues = r['dues'] is Map ? Map<String, dynamic>.from(r['dues'] as Map) : null;
            final pending = r['status'] == 'pending';
            return Card(
              child: Padding(
                padding: const EdgeInsets.all(14),
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Text('${r['student_name']}', style: GoogleFonts.dmSans(fontSize: 15, fontWeight: FontWeight.w800)),
                  Text('Room ${r['room_number'] ?? '-'} · Bed ${r['bed_number'] ?? '-'} · ${_status(r['status'])}', style: GoogleFonts.dmSans(fontSize: 12)),
                  const SizedBox(height: 6),
                  Text('Reason: ${r['reason'] ?? '-'}', style: GoogleFonts.dmSans(fontSize: 13)),
                  if (dues != null) ...[
                    const SizedBox(height: 8),
                    Text(
                      dues['clear'] == true
                          ? 'Dues: all paid'
                          : 'Dues: ${dues['unpaid_rent_count']} unpaid rent (${formatPkr(dues['unpaid_rent_amount'])}), ${dues['unpaid_penalty_count']} unpaid penalties (${formatPkr(dues['unpaid_penalty_amount'])})',
                      style: GoogleFonts.dmSans(fontSize: 13, fontWeight: FontWeight.w700, color: dues['clear'] == true ? Colors.green.shade700 : Colors.orange.shade800),
                    ),
                  ],
                  if (pending) ...[
                    const SizedBox(height: 10),
                    Row(children: [
                      Expanded(child: OutlinedButton(onPressed: () => _review(r, 'rejected'), child: const Text('Reject'))),
                      const SizedBox(width: 10),
                      Expanded(
                        child: FilledButton(
                          onPressed: dues?['clear'] == true ? () => _review(r, 'approved') : null,
                          child: Text(dues?['clear'] == true ? 'Approve' : 'Dues not clear'),
                        ),
                      ),
                    ]),
                  ],
                ]),
              ),
            );
          }).toList());
        },
      ),
    );
  }

  String _status(dynamic s) => switch (s?.toString()) {
        'pending' => 'Waiting for you',
        'approved' => 'Approved',
        'rejected' => 'Rejected',
        _ => '${s ?? ''}',
      };
}
