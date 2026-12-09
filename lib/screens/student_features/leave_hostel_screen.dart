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
  final _feedback = TextEditingController();
  int _rating = 0;
  bool _sending = false;

  @override
  void dispose() {
    _reason.dispose();
    _feedback.dispose();
    super.dispose();
  }

  Future<Map<String, dynamic>> _load() async => Map<String, dynamic>.from(await Api().getJson('/api/student/leave-requests') as Map);

  Future<void> _send() async {
    final reason = _reason.text.trim();
    if (reason.length < 3) return showSnack(context, 'Please write a short reason for leaving.', error: true);
    final feedback = _feedback.text.trim();
    if (feedback.isNotEmpty && _rating == 0) return showSnack(context, 'Choose a star rating for your feedback.', error: true);
    setState(() => _sending = true);
    try {
      final result = await Api().postJson('/api/student/leave-requests', {
        'reason': reason,
        if (_rating > 0) 'rating': _rating,
        if (feedback.isNotEmpty) 'feedback': feedback,
      });
      if (!mounted) return;
      _reason.clear();
      _feedback.clear();
      setState(() => _rating = 0);
      final reviewed = result is Map && result['review_saved'] == true;
      showSnack(context, reviewed
          ? 'Request sent and your feedback was added to the hostel reviews. Your warden will check your dues.'
          : 'Request sent. Your warden will check your dues.');
      _key.currentState?.reload();
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  TextStyle _text(double size, {FontWeight weight = FontWeight.w500, Color color = Colors.white}) =>
      GoogleFonts.dmSans(fontSize: size, fontWeight: weight, color: color, height: 1.45);

  Widget _card({required Widget child, Color? border}) => Container(
        width: double.infinity,
        padding: const EdgeInsets.all(18),
        decoration: BoxDecoration(
          color: const Color(0xB0003030),
          borderRadius: BorderRadius.circular(18),
          border: Border.all(color: border ?? const Color(0xFF15514E)),
        ),
        child: child,
      );

  Widget _duesRow(IconData icon, String label, String value) => Padding(
        padding: const EdgeInsets.symmetric(vertical: 6),
        child: Row(children: [
          Icon(icon, size: 20, color: Colors.orange.shade200),
          const SizedBox(width: 10),
          Expanded(child: Text(label, style: _text(15))),
          Text(value, style: _text(15, weight: FontWeight.w800)),
        ]),
      );

  Widget _dues(Map<String, dynamic> dues) {
    final clear = dues['clear'] == true;
    if (clear) {
      return _card(
        border: AppTheme.tealMint.withOpacity(.5),
        child: Row(children: [
          const Icon(Icons.verified_rounded, color: AppTheme.tealMint),
          const SizedBox(width: 10),
          Expanded(child: Text('Your dues are clear. You can send your leave request.', style: _text(15, weight: FontWeight.w700, color: AppTheme.tealMint))),
        ]),
      );
    }
    final rentAmount = num.tryParse('${dues['unpaid_rent_amount'] ?? 0}') ?? 0;
    final penaltyAmount = num.tryParse('${dues['unpaid_penalty_amount'] ?? 0}') ?? 0;
    return _card(
      border: Colors.orange.shade300.withOpacity(.6),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [
          Icon(Icons.warning_amber_rounded, color: Colors.orange.shade300),
          const SizedBox(width: 10),
          Text('Unpaid dues', style: _text(17, weight: FontWeight.w800, color: Colors.orange.shade200)),
        ]),
        const SizedBox(height: 10),
        _duesRow(Icons.receipt_long_rounded, 'Rent · ${dues['unpaid_rent_count'] ?? 0} unpaid bill(s)', formatPkr(rentAmount)),
        _duesRow(Icons.gavel_rounded, 'Penalties · ${dues['unpaid_penalty_count'] ?? 0} unpaid', formatPkr(penaltyAmount)),
        const Divider(color: Color(0x33FFFFFF), height: 18),
        Row(children: [
          Expanded(child: Text('Total to pay', style: _text(15, weight: FontWeight.w800))),
          Text(formatPkr(rentAmount + penaltyAmount), style: _text(17, weight: FontWeight.w800, color: Colors.orange.shade200)),
        ]),
        const SizedBox(height: 10),
        Text('Please clear your pending dues first. Your warden can only approve a leave request when nothing is unpaid.',
            style: _text(14, color: const Color(0xFFD6ECE9))),
      ]),
    );
  }

  Widget _stars() => Wrap(spacing: 2, children: [
        for (var i = 1; i <= 5; i++)
          IconButton(
            tooltip: '$i star${i == 1 ? '' : 's'}',
            onPressed: () => setState(() => _rating = _rating == i ? 0 : i),
            icon: Icon(i <= _rating ? Icons.star_rounded : Icons.star_outline_rounded, size: 32, color: Colors.amber.shade400),
          ),
      ]);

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
          final duesClear = dues == null || dues['clear'] == true;
          return ListView(padding: const EdgeInsets.all(18), children: [
            Text('Request to leave ${widget.hostelName}', style: _text(19, weight: FontWeight.w800)),
            const SizedBox(height: 6),
            Text('Your warden checks that your rent and penalties are paid. Once approved, your bed is freed, your resident portal for this hostel closes and you can move into the next hostel you booked.',
                style: _text(14, color: const Color(0xFFD6ECE9))),
            const SizedBox(height: 16),
            if (dues != null) _dues(dues),
            const SizedBox(height: 16),
            if (pending)
              _card(child: Text('Your leave request is waiting for the warden.', style: _text(15, weight: FontWeight.w700)))
            else if (duesClear) ...[
              Text('Reason for leaving *', style: _text(15, weight: FontWeight.w800)),
              const SizedBox(height: 8),
              TextField(
                controller: _reason,
                maxLines: 3,
                maxLength: 1000,
                style: _text(15),
                decoration: const InputDecoration(hintText: 'e.g. moving closer to my university'),
              ),
              const SizedBox(height: 12),
              Text('Feedback about the hostel (optional)', style: _text(15, weight: FontWeight.w800)),
              const SizedBox(height: 4),
              Text('Shown in the hostel\'s reviews to help other students.', style: _text(13, color: const Color(0xFFD6ECE9))),
              _stars(),
              TextField(
                controller: _feedback,
                maxLines: 3,
                maxLength: 2000,
                style: _text(15),
                decoration: const InputDecoration(hintText: 'What was good, what could be better?'),
              ),
              const SizedBox(height: 10),
              Center(
                child: SizedBox(
                  width: 280,
                  height: 48,
                  child: FilledButton.icon(
                    onPressed: _sending ? null : _send,
                    icon: const Icon(Icons.logout_rounded),
                    label: Text(_sending ? 'Sending…' : 'Send leave request', style: _text(15, weight: FontWeight.w700)),
                  ),
                ),
              ),
            ],
            if (requests.isNotEmpty) ...[
              const SizedBox(height: 22),
              Text('Your requests', style: _text(16, weight: FontWeight.w800)),
              const SizedBox(height: 8),
              ...requests.map((r) => Padding(
                    padding: const EdgeInsets.only(bottom: 10),
                    child: _card(
                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Text('${r['hostel_name']} · ${_status(r['status']?.toString())}', style: _text(15, weight: FontWeight.w800)),
                        const SizedBox(height: 4),
                        Text('Reason: ${r['reason'] ?? ''}', style: _text(14, color: const Color(0xFFD6ECE9))),
                        if ((r['review_note'] ?? '').toString().isNotEmpty)
                          Text('Warden: ${r['review_note']}', style: _text(14, color: const Color(0xFFD6ECE9))),
                        // Round 18: when it was sent and reviewed.
                        const SizedBox(height: 6),
                        Text('Requested: ${fmtDate(r['created_at'], time: true)}', style: _text(12, color: const Color(0xFFA9CFC9))),
                        if (r['reviewed_at'] != null)
                          Text('Reviewed: ${fmtDate(r['reviewed_at'], time: true)}', style: _text(12, color: const Color(0xFFA9CFC9))),
                      ]),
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
