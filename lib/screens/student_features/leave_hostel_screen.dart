import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../utils/currency.dart';
import '../../widgets/feature_ui.dart';

/// Student asks to leave the current hostel. The warden checks that rent and
/// penalties are paid, then approves; the student's portal for that hostel
/// closes and they can book another hostel.
class LeaveHostelScreen extends StatefulWidget {
  const LeaveHostelScreen({super.key, required this.hostelName});
  final String hostelName;

  @override
  State<LeaveHostelScreen> createState() => _LeaveHostelScreenState();
}

class _LeaveHostelScreenState extends State<LeaveHostelScreen> {
  final _key = GlobalKey<AsyncViewState<Map<String, dynamic>>>();
  final _reason = TextEditingController();
  bool _sending = false;

  @override
  void dispose() {
    _reason.dispose();
    super.dispose();
  }

  Future<Map<String, dynamic>> _load() async => Map<String, dynamic>.from(await Api().getJson('/api/student/leave-requests') as Map);

  Future<void> _send() async {
    final reason = _reason.text.trim();
    if (reason.length < 3) return showSnack(context, 'Please write a short reason.', error: true);
    setState(() => _sending = true);
    try {
      await Api().postJson('/api/student/leave-requests', {'reason': reason});
      if (!mounted) return;
      _reason.clear();
      showSnack(context, 'Request sent. Your warden will check your dues.');
      _key.currentState?.reload();
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Leave hostel',
      body: AsyncView<Map<String, dynamic>>(
        key: _key,
        loader: _load,
        builder: (context, data, reload) {
          final requests = (data['requests'] as List? ?? []).whereType<Map>().map((e) => Map<String, dynamic>.from(e)).toList();
          final dues = data['dues'] is Map ? Map<String, dynamic>.from(data['dues'] as Map) : null;
          final pending = requests.any((r) => r['status'] == 'pending');
          return ListView(padding: const EdgeInsets.all(16), children: [
            Text('Request to leave ${widget.hostelName}', style: GoogleFonts.dmSans(fontSize: 16, fontWeight: FontWeight.w800, color: Colors.white)),
            const SizedBox(height: 6),
            Text('Your warden checks that your rent and penalties are paid. Once approved, your student portal for this hostel closes and you can book another hostel. You and the hostel are both notified.',
                style: GoogleFonts.dmSans(fontSize: 13, height: 1.45, color: const Color(0xFFB7D8D4))),
            const SizedBox(height: 14),
            if (dues != null)
              Container(
                padding: const EdgeInsets.all(14),
                decoration: BoxDecoration(color: const Color(0xB0003030), borderRadius: BorderRadius.circular(16), border: Border.all(color: const Color(0xFF15514E))),
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Text(dues['clear'] == true ? 'Your dues are clear' : 'You have unpaid dues',
                      style: GoogleFonts.dmSans(fontSize: 14, fontWeight: FontWeight.w800, color: dues['clear'] == true ? AppTheme.tealMint : Colors.orange.shade300)),
                  if (dues['clear'] != true) ...[
                    const SizedBox(height: 6),
                    Text('Rent: ${dues['unpaid_rent_count']} unpaid (${formatPkr(dues['unpaid_rent_amount'])})\nPenalties: ${dues['unpaid_penalty_count']} unpaid (${formatPkr(dues['unpaid_penalty_amount'])})',
                        style: GoogleFonts.dmSans(fontSize: 13, height: 1.5, color: Colors.white)),
                    const SizedBox(height: 4),
                    Text('Pay these first; the warden can only approve when they are clear.', style: GoogleFonts.dmSans(fontSize: 12, color: const Color(0xFFB7D8D4))),
                  ],
                ]),
              ),
            const SizedBox(height: 14),
            if (!pending) ...[
              TextField(
                controller: _reason,
                maxLines: 3,
                maxLength: 1000,
                decoration: const InputDecoration(labelText: 'Reason for leaving', hintText: 'e.g. moving closer to my university'),
              ),
              const SizedBox(height: 8),
              FilledButton.icon(
                onPressed: _sending ? null : _send,
                icon: const Icon(Icons.logout_rounded),
                label: Text(_sending ? 'Sending…' : 'Send leave request'),
              ),
            ],
            if (requests.isNotEmpty) ...[
              const SizedBox(height: 20),
              Text('Your requests', style: GoogleFonts.dmSans(fontSize: 14, fontWeight: FontWeight.w800, color: Colors.white)),
              const SizedBox(height: 8),
              ...requests.map((r) => Card(
                    child: ListTile(
                      title: Text('${r['hostel_name']} · ${_status(r['status']?.toString())}'),
                      subtitle: Text([r['reason'], if ((r['review_note'] ?? '').toString().isNotEmpty) 'Warden: ${r['review_note']}'].whereType<Object>().join('\n')),
                    ),
                  )),
            ],
          ]);
        },
      ),
    );
  }

  String _status(String? s) => switch (s) {
        'pending' => 'Waiting for warden',
        'approved' => 'Approved',
        'rejected' => 'Not approved',
        _ => s ?? '',
      };
}
