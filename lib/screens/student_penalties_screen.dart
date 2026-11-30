import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:file_picker/file_picker.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:pdf/widgets.dart' as pw;
import 'package:printing/printing.dart';

import '../api.dart';
import '../theme.dart';
import '../utils/currency.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';

class StudentPenaltiesScreen extends StatefulWidget {
  const StudentPenaltiesScreen({super.key});

  @override
  State<StudentPenaltiesScreen> createState() => _StudentPenaltiesScreenState();
}

class _StudentPenaltiesScreenState extends State<StudentPenaltiesScreen> {
  List<Map<String, dynamic>> _penalties = const [];
  bool _loading = true;
  bool _exporting = false;
  bool _submitting = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final result = await Api().getStudentPenalties();
      if (!mounted) return;
      setState(() {
        _penalties = result
            .whereType<Map>()
            .map((row) => Map<String, dynamic>.from(row))
            .toList();
      });
    } catch (error) {
      if (mounted) {
        setState(
          () => _error = error.toString().replaceFirst('Exception: ', ''),
        );
      }
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  double _amount(dynamic value) =>
      double.tryParse(value?.toString() ?? '') ?? 0;

  String _money(dynamic value) => formatPkr(value);

  String _date(dynamic value) {
    final parsed = DateTime.tryParse(value?.toString() ?? '');
    if (parsed == null) return 'Date unavailable';
    const months = [
      'January', 'February', 'March', 'April', 'May', 'June',
      'July', 'August', 'September', 'October', 'November', 'December',
    ];
    const days = [
      'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday',
    ];
    return '${days[parsed.weekday - 1]}, ${parsed.day} ${months[parsed.month - 1]} ${parsed.year}';
  }

  String _dateTime(dynamic value) {
    final parsed = DateTime.tryParse(value?.toString() ?? '')?.toLocal();
    if (parsed == null) return 'Date and time unavailable';
    final hour = parsed.hour % 12 == 0 ? 12 : parsed.hour % 12;
    final suffix = parsed.hour >= 12 ? 'PM' : 'AM';
    return '${_date(value)} · $hour:${parsed.minute.toString().padLeft(2, '0')} $suffix';
  }

  Future<void> _downloadHistory() async {
    if (_exporting) return;
    setState(() => _exporting = true);
    try {
      final pdf = pw.Document();
      final outstanding = _penalties.where((item) => item['status']?.toString() != 'paid').fold<double>(0, (sum, item) => sum + _amount(item['amount']));
      final paid = _penalties.where((item) => item['status']?.toString() == 'paid').fold<double>(0, (sum, item) => sum + _amount(item['amount']));
      final money = formatPkr;
      final rows = _penalties.map((item) => <String>[
        item['reason']?.toString() ?? 'Penalty',
        item['hostel_name']?.toString() ?? 'Hostel',
        _date(item['penalty_date']),
        money(item['amount']),
        item['payment_method']?.toString() ?? '—',
        item['status']?.toString() ?? 'unpaid',
        item['payment_paid_at'] == null && item['paid_at'] == null
            ? '—'
            : _dateTime(item['payment_paid_at'] ?? item['paid_at']),
      ]).toList();
      pdf.addPage(pw.MultiPage(build: (_) => [
        pw.Text('StayBuddy - Penalty History', style: pw.TextStyle(fontSize: 21, fontWeight: pw.FontWeight.bold)),
        pw.SizedBox(height: 5),
        pw.Text('Generated: ${_dateTime(DateTime.now().toIso8601String())}'),
        pw.SizedBox(height: 18),
        pw.Table.fromTextArray(headers: const ['Total penalties', 'Paid', 'Outstanding', 'Records'], data: [[money(_penalties.fold<double>(0, (sum, item) => sum + _amount(item['amount']))), money(paid), money(outstanding), '${_penalties.length}']]),
        pw.SizedBox(height: 18),
        pw.Text('Complete penalty and payment history', style: pw.TextStyle(fontSize: 14, fontWeight: pw.FontWeight.bold)),
        pw.SizedBox(height: 6),
        if (rows.isEmpty) pw.Text('No penalties have been assigned.') else pw.Table.fromTextArray(headers: const ['Reason', 'Hostel', 'Assigned', 'Amount', 'Method', 'Status', 'Paid date'], data: rows),
      ]));
      await Printing.sharePdf(bytes: await pdf.save(), filename: 'staybuddy-penalty-history-${DateTime.now().toIso8601String().split('T').first}.pdf');
    } catch (error) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    } finally {
      if (mounted) setState(() => _exporting = false);
    }
  }

  Future<void> _submitPayment(Map<String, dynamic> penalty, {required String method, PlatformFile? receipt}) async {
    final id = int.tryParse('${penalty['id'] ?? ''}');
    if (id == null || _submitting) return;
    setState(() => _submitting = true);
    try {
      if (method == 'online') {
        if (receipt == null) throw Exception('Choose an image of your payment evidence.');
        final bytes = await receipt.readAsBytes();
        if (bytes.isEmpty || bytes.length > 5 * 1024 * 1024) throw Exception('Receipt must be 5 MB or smaller.');
        final extension = (receipt.extension ?? '').toLowerCase();
        final mime = switch (extension) {
          'png' => 'image/png',
          'webp' => 'image/webp',
          _ => 'image/jpeg',
        };
        await Api().submitStudentPenaltyPayment(penaltyId: id, method: method, filename: receipt.name, contentType: mime, contentBase64: base64Encode(bytes));
      } else {
        await Api().submitStudentPenaltyPayment(penaltyId: id, method: method);
      }
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(method == 'cash' ? 'Cash payment sent to the warden for confirmation.' : 'Receipt uploaded. The warden will review it.')));
      await _load();
    } catch (error) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    } finally {
      if (mounted) setState(() => _submitting = false);
    }
  }

  Future<void> _showPaymentOptions(Map<String, dynamic> penalty) async {
    final destinations = (penalty['payment_destinations'] as List? ?? const []).whereType<Map>().map((row) => Map<String, dynamic>.from(row)).toList();
    var method = destinations.isEmpty ? 'cash' : 'online';
    PlatformFile? receipt;
    await showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.transparent,
      builder: (sheetContext) => StatefulBuilder(builder: (context, setLocal) => SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 560),
            child: Container(
            margin: const EdgeInsets.fromLTRB(12, 12, 12, 10),
            decoration: BoxDecoration(
              gradient: const LinearGradient(begin: Alignment.topLeft, end: Alignment.bottomRight, colors: [Color(0xFF0A625C), Color(0xFF063B3B)]),
              borderRadius: BorderRadius.circular(28),
              border: Border.all(color: AppTheme.tealMint.withOpacity(.28)),
              boxShadow: [BoxShadow(color: Colors.black.withOpacity(.3), blurRadius: 30, offset: const Offset(0, 12))],
            ),
            child: Padding(
              padding: EdgeInsets.fromLTRB(20, 12, 20, MediaQuery.viewInsetsOf(context).bottom + 18),
              child: SingleChildScrollView(child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
                Center(child: Container(width: 42, height: 4, decoration: BoxDecoration(color: Colors.white38, borderRadius: BorderRadius.circular(4)))),
                const SizedBox(height: 17),
                Row(children: [
                  Container(width: 44, height: 44, decoration: BoxDecoration(color: AppTheme.tealMint.withOpacity(.14), borderRadius: BorderRadius.circular(14)), child: const Icon(Icons.receipt_long_rounded, color: AppTheme.tealMint)),
                  const SizedBox(width: 12),
                  Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    Text('Pay penalty', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 17, fontWeight: FontWeight.w800)),
                    const SizedBox(height: 2),
                    Text(_money(penalty['amount']), style: GoogleFonts.dmSans(color: AppTheme.tealMint, fontSize: 13, fontWeight: FontWeight.w800)),
                  ])),
                  IconButton(onPressed: () => Navigator.pop(sheetContext), tooltip: 'Close', icon: const Icon(Icons.close_rounded, color: Colors.white70)),
                ]),
                const SizedBox(height: 10),
                Text('Upload an image of your online payment evidence. The warden will verify it and record the actual payment date and method.', style: GoogleFonts.dmSans(color: const Color(0xFFD2E8E4), fontSize: 11, height: 1.5)),
                if (destinations.isEmpty) ...[
                  const SizedBox(height: 13),
                  Container(padding: const EdgeInsets.all(12), decoration: BoxDecoration(color: Colors.white.withOpacity(.055), borderRadius: BorderRadius.circular(15), border: Border.all(color: Colors.white.withOpacity(.09))), child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    const Icon(Icons.info_outline_rounded, color: AppTheme.tealMint, size: 19),
                    const SizedBox(width: 9),
                    Expanded(child: Text('You can still submit an online payment image for review, or report a cash payment to the warden.', style: GoogleFonts.dmSans(color: const Color(0xFFD2E8E4), fontSize: 11, height: 1.45))),
                  ])),
                ],
                const SizedBox(height: 11),
                _paymentChoice(title: 'Online transfer', subtitle: 'Upload an image of your payment evidence', selected: method == 'online', onTap: () => setLocal(() => method = 'online')),
                _paymentChoice(title: 'Cash paid to warden', subtitle: 'Send a cash payment for approval', selected: method == 'cash', onTap: () => setLocal(() => method = 'cash')),
                if (method == 'online') ...[
                  const SizedBox(height: 9),
                  OutlinedButton.icon(
                    onPressed: () async {
                      try {
                        final picked = await FilePicker.pickFiles(
                          dialogTitle: 'Choose payment receipt',
                          type: FileType.custom,
                          allowedExtensions: const ['jpg', 'jpeg', 'png', 'webp'],
                        );
                        if (picked.isNotEmpty) setLocal(() => receipt = picked.first);
                      } catch (error) {
                        if (sheetContext.mounted) {
                          ScaffoldMessenger.of(sheetContext).showSnackBar(
                            SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))),
                          );
                        }
                      }
                    },
                    icon: const Icon(Icons.attach_file_rounded),
                    label: Text(receipt?.name ?? 'Choose payment evidence image', maxLines: 1, overflow: TextOverflow.ellipsis),
                    style: OutlinedButton.styleFrom(foregroundColor: Colors.white, minimumSize: const Size.fromHeight(46), side: BorderSide(color: AppTheme.tealMint.withOpacity(.5)), shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14))),
                  ),
                ],
                const SizedBox(height: 15),
                SizedBox(width: double.infinity, child: FilledButton.icon(
                  onPressed: _submitting ? null : () async {
                    if (method == 'online' && receipt == null) {
                      ScaffoldMessenger.of(sheetContext).showSnackBar(const SnackBar(content: Text('Choose an image of your payment evidence.')));
                      return;
                    }
                    Navigator.pop(sheetContext);
                    await _submitPayment(penalty, method: method, receipt: receipt);
                  },
                  icon: _submitting ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white)) : Icon(method == 'cash' ? Icons.check_circle_outline_rounded : Icons.upload_file_rounded),
                  label: Text(_submitting ? 'Submitting…' : method == 'cash' ? 'Submit cash for confirmation' : 'Upload receipt for review'),
                  style: FilledButton.styleFrom(backgroundColor: AppTheme.teal, foregroundColor: Colors.white, minimumSize: const Size.fromHeight(48), shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(15))),
                )),
              ])),
            ),
            ),
          ),
        ),
      )),
    );
  }

  Widget _paymentChoice({
    required String title,
    required String subtitle,
    required bool selected,
    required VoidCallback onTap,
  }) => Padding(
        padding: const EdgeInsets.only(bottom: 7),
        child: Material(
          color: selected
              ? AppTheme.tealMint.withOpacity(.13)
              : Colors.white.withOpacity(.035),
          borderRadius: BorderRadius.circular(15),
          child: InkWell(
            onTap: onTap,
            borderRadius: BorderRadius.circular(15),
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 9),
              child: Row(children: [
                Icon(
                  selected
                      ? Icons.radio_button_checked_rounded
                      : Icons.radio_button_off_rounded,
                  color: selected ? AppTheme.tealMint : Colors.white54,
                  size: 20,
                ),
                const SizedBox(width: 11),
                Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Text(title, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 12, fontWeight: FontWeight.w700)),
                  const SizedBox(height: 2),
                  Text(subtitle, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 10)),
                ])),
                if (selected) const Icon(Icons.check_rounded, color: AppTheme.tealMint, size: 18),
              ]),
            ),
          ),
        ),
      );

  InputDecoration _paymentFieldDecoration(String label) => InputDecoration(
        labelText: label,
        labelStyle: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 11),
        filled: true,
        fillColor: const Color(0x44001C1B),
        contentPadding: const EdgeInsets.symmetric(horizontal: 13, vertical: 13),
        enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(13), borderSide: BorderSide(color: Colors.white.withOpacity(.12))),
        focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(13), borderSide: const BorderSide(color: AppTheme.tealMint)),
      );

  @override
  Widget build(BuildContext context) => ResponsiveShell(
        child: Scaffold(
          backgroundColor: Colors.transparent,
          body: VideoBackground(
            assetPath: 'assets/images/background.mp4',
            overlayOpacity: .48,
            tintColor: AppTheme.tealDeep,
            tintOpacity: .34,
            cardMargin: const EdgeInsets.all(14),
            cardRadius: 32,
            child: SafeArea(
              child: Column(
                children: [
                  Padding(
                    padding: const EdgeInsets.fromLTRB(12, 8, 16, 8),
                    child: Row(
                      children: [
                        IconButton(
                          onPressed: () => Navigator.pop(context),
                          icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                        ),
                        Expanded(
                          child: Text(
                            'My Penalties & Payments',
                            style: GoogleFonts.dmSans(
                              color: Colors.white,
                              fontSize: 17,
                              fontWeight: FontWeight.w800,
                            ),
                          ),
                        ),
                        IconButton(
                          tooltip: 'Download penalty history PDF',
                          onPressed: _exporting ? null : _downloadHistory,
                          icon: _exporting
                              ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: AppTheme.tealMint))
                              : const Icon(Icons.picture_as_pdf_rounded, color: AppTheme.tealMint),
                        ),
                        IconButton(
                          tooltip: 'Refresh penalties',
                          onPressed: _loading ? null : _load,
                          icon: const Icon(Icons.refresh_rounded, color: AppTheme.tealMint),
                        ),
                      ],
                    ),
                  ),
                  Expanded(
                    child: Center(
                      child: SizedBox(
                        width: ResponsiveShell.isWebPreview(context)
                            ? 780
                            : double.infinity,
                        child: _loading
                            ? const Center(
                                child: CircularProgressIndicator(
                                  color: AppTheme.tealMint,
                                ),
                              )
                            : RefreshIndicator(
                                onRefresh: _load,
                                color: AppTheme.tealMint,
                                child: ListView(
                                  physics:
                                      const AlwaysScrollableScrollPhysics(),
                                  padding: const EdgeInsets.fromLTRB(
                                    20,
                                    14,
                                    20,
                                    28,
                                  ),
                                  children: [
                                    _summary(),
                                    const SizedBox(height: 18),
                                    if (_error != null)
                                      _empty(_error!, Icons.cloud_off_rounded)
                                    else if (_penalties.isEmpty)
                                      _empty(
                                        'No penalties have been assigned to you.',
                                        Icons.verified_outlined,
                                      )
                                    else
                                      ..._penalties.map(_penaltyCard),
                                  ],
                                ),
                              ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      );

  Widget _summary() {
    final outstanding = _penalties
        .where((item) => item['status']?.toString().toLowerCase() != 'paid')
        .fold<double>(0, (total, item) => total + _amount(item['amount']));
    final paid = _penalties
        .where((item) => item['status']?.toString().toLowerCase() == 'paid')
        .fold<double>(0, (total, item) => total + _amount(item['amount']));
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        gradient: const LinearGradient(
          colors: [Color(0xFF075A52), Color(0xFF073D3B)],
        ),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: AppTheme.tealMint.withOpacity(.3)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text('Penalty summary', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800)),
          const SizedBox(height: 12),
          _summaryRow('Outstanding', _money(outstanding), AppTheme.tealMint),
          const SizedBox(height: 7),
          _summaryRow('Paid', _money(paid), AppTheme.tealMint),
          const SizedBox(height: 7),
          _summaryRow('Penalty records', '${_penalties.length}', Colors.white),
        ],
      ),
    );
  }

  Widget _summaryRow(String label, String value, Color color) => Row(
        children: [
          Expanded(child: Text(label, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 12))),
          Text(value, style: GoogleFonts.dmSans(color: color, fontSize: 12, fontWeight: FontWeight.w800)),
        ],
      );

  Widget _penaltyCard(Map<String, dynamic> item) {
    final paid = item['status']?.toString().toLowerCase() == 'paid';
    final statusColor = AppTheme.tealMint;
    return Container(
      margin: const EdgeInsets.only(bottom: 11),
      padding: const EdgeInsets.all(15),
      decoration: BoxDecoration(
        color: const Color(0xD000292A),
        borderRadius: BorderRadius.circular(19),
        border: Border.all(color: statusColor.withOpacity(.23)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Container(
                width: 42,
                height: 42,
                decoration: BoxDecoration(color: statusColor.withOpacity(.12), borderRadius: BorderRadius.circular(13)),
                child: Icon(paid ? Icons.receipt_long_rounded : Icons.warning_amber_rounded, color: statusColor),
              ),
              const SizedBox(width: 11),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(item['reason']?.toString() ?? 'Penalty', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 13)),
                    const SizedBox(height: 3),
                    Text(item['hostel_name']?.toString() ?? 'Hostel', style: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 10.5)),
                  ],
                ),
              ),
              Text(paid ? 'PAID' : 'UNPAID', style: GoogleFonts.dmSans(color: statusColor, fontWeight: FontWeight.w800, fontSize: 9)),
            ],
          ),
          const SizedBox(height: 13),
          _detail('Penalty amount', _money(item['amount'])),
          _detail('Assigned date', _date(item['penalty_date'])),
          _detail('Recorded date / time', _dateTime(item['created_at'])),
          if ((item['note']?.toString().trim().isNotEmpty ?? false))
            _detail('Details', item['note'].toString()),
          if ((item['assigned_by_name']?.toString().trim().isNotEmpty ?? false))
            _detail('Assigned by', item['assigned_by_name'].toString()),
          const Divider(color: Color(0x332ED6B0), height: 20),
          if (paid) ...[
            _detail('Payment record', 'Paid · ${_dateTime(item['paid_at'])}'),
            if ((item['paid_by_name']?.toString().trim().isNotEmpty ?? false))
              _detail('Recorded by', item['paid_by_name'].toString()),
            _detail('Payment method', item['payment_method']?.toString() ?? 'Not recorded'),
          ] else if (item['status']?.toString() == 'payment_submitted') ...[
            _detail('Payment submitted', item['payment_method']?.toString() ?? 'Awaiting review'),
            _detail('Review status', 'Awaiting warden confirmation'),
          ] else ...[
            _detail('Payment record', 'No payment recorded yet'),
            const SizedBox(height: 7),
            SizedBox(width: double.infinity, child: OutlinedButton.icon(
              onPressed: _submitting ? null : () => _showPaymentOptions(item),
              icon: const Icon(Icons.payments_outlined),
              label: const Text('Pay penalty'),
              style: OutlinedButton.styleFrom(foregroundColor: AppTheme.tealMint, side: BorderSide(color: AppTheme.tealMint.withOpacity(.4)), shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(13))),
            )),
          ],
        ],
      ),
    );
  }

  Widget _detail(String label, String value) => Padding(
        padding: const EdgeInsets.only(bottom: 7),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            SizedBox(width: 105, child: Text(label, style: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 10.5))),
            const SizedBox(width: 9),
            Expanded(child: Text(value, textAlign: TextAlign.right, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 10.5, fontWeight: FontWeight.w700))),
          ],
        ),
      );

  Widget _empty(String text, IconData icon) => Container(
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(color: const Color(0xC900292A), borderRadius: BorderRadius.circular(17), border: Border.all(color: Colors.white.withOpacity(.1))),
        child: Row(children: [Icon(icon, color: AppTheme.tealMint), const SizedBox(width: 10), Expanded(child: Text(text, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 12)))]),
      );
}
