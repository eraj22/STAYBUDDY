import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:pdf/pdf.dart';
import 'package:pdf/widgets.dart' as pw;
import 'package:printing/printing.dart';
import 'package:url_launcher/url_launcher.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import '../student_features/photo_gallery.dart';
import 'parent_child_switcher.dart';

/// P-1: the child's hostel, room and amenities, staff contacts, and
/// downloadable rent statements / receipts (generated as PDF).
class ParentHostelDocsScreen extends StatefulWidget {
  const ParentHostelDocsScreen({super.key});

  @override
  State<ParentHostelDocsScreen> createState() => _ParentHostelDocsScreenState();
}

class _ParentHostelDocsScreenState extends State<ParentHostelDocsScreen> with ParentChildState {
  final _key = GlobalKey<AsyncViewState<(Map<String, dynamic>, Map<String, dynamic>)>>();

  @override
  void initState() {
    super.initState();
    loadChildren();
  }

  @override
  void onChildChanged() => _key.currentState?.reload();

  Future<(Map<String, dynamic>, Map<String, dynamic>)> _load() async {
    final id = childId!;
    final results = await Future.wait([Api().parentChildHostel(id), Api().parentFeeStatement(id)]);
    return (results[0], results[1]);
  }

  String _money(dynamic v) {
    final n = asDouble(v) ?? 0;
    return 'PKR ${n.round().toString().replaceAllMapped(RegExp(r'(\d)(?=(\d{3})+$)'), (m) => '${m[1]},')}';
  }

  Future<void> _downloadStatement(String childName, Map<String, dynamic> statement) async {
    final invoices = Api().listOf(statement['invoices']);
    final doc = pw.Document();
    doc.addPage(pw.MultiPage(
      pageFormat: PdfPageFormat.a4,
      build: (_) => [
        pw.Text('StayBuddy rent statement', style: pw.TextStyle(fontSize: 20, fontWeight: pw.FontWeight.bold)),
        pw.SizedBox(height: 4),
        pw.Text('Resident: $childName'),
        pw.Text('Generated: ${fmtDate(DateTime.now(), time: true)}'),
        pw.SizedBox(height: 14),
        pw.TableHelper.fromTextArray(
          headers: ['Month', 'Due date', 'Amount', 'Paid', 'Remaining', 'Status'],
          data: invoices
              .map((i) => [
                    fmtDate(i['billing_month']),
                    fmtDate(i['due_date']),
                    _money(i['amount']),
                    _money(i['paid_amount']),
                    _money(i['remaining_amount']),
                    titleCase(i['status']),
                  ])
              .toList(),
        ),
        pw.SizedBox(height: 10),
        pw.Text('Total outstanding: ${_money(invoices.fold<double>(0, (s, i) => s + (asDouble(i['remaining_amount']) ?? 0)))}',
            style: pw.TextStyle(fontWeight: pw.FontWeight.bold)),
      ],
    ));
    await Printing.sharePdf(bytes: await doc.save(), filename: 'staybuddy-statement-${childName.replaceAll(' ', '-').toLowerCase()}.pdf');
  }

  Future<void> _downloadReceipt(String childName, Map<String, dynamic> invoice) async {
    final doc = pw.Document();
    doc.addPage(pw.Page(
      pageFormat: PdfPageFormat.a5,
      build: (_) => pw.Column(crossAxisAlignment: pw.CrossAxisAlignment.start, children: [
        pw.Text('Rent receipt', style: pw.TextStyle(fontSize: 18, fontWeight: pw.FontWeight.bold)),
        pw.SizedBox(height: 10),
        pw.Text('Resident: $childName'),
        pw.Text('Hostel: ${invoice['hostel_name'] ?? ''}'),
        pw.Text('Invoice #${invoice['id']} — ${invoice['title'] ?? 'Monthly hostel fee'}'),
        pw.Text('Billing month: ${fmtDate(invoice['billing_month'])}'),
        pw.SizedBox(height: 8),
        pw.Text('Amount: ${_money(invoice['amount'])}'),
        pw.Text('Paid: ${_money(invoice['paid_amount'])}${invoice['last_paid_on'] != null ? ' on ${fmtDate(invoice['last_paid_on'])}' : ''}'),
        pw.Text('Status: ${titleCase(invoice['status'])}'),
        pw.SizedBox(height: 16),
        pw.Text('Payment is verified by the hostel warden. No online payment was taken by StayBuddy.', style: const pw.TextStyle(fontSize: 9)),
      ]),
    ));
    await Printing.sharePdf(bytes: await doc.save(), filename: 'staybuddy-receipt-${invoice['id']}.pdf');
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Hostel & rent documents',
      body: !childrenLoaded
          ? const Center(child: CircularProgressIndicator(color: FX.accent))
          : childId == null
              ? noChild()
              : Column(children: [
                  childHeader(),
                  Expanded(
                    child: AsyncView<(Map<String, dynamic>, Map<String, dynamic>)>(
                      key: _key,
                      loader: _load,
                      builder: (context, data, reload) {
                        final (info, statement) = data;
                        final api = Api();
                        final hostel = api.mapOf(info['hostel']);
                        final booking = api.mapOf(info['booking']);
                        final student = api.mapOf(info['student']);
                        final wardens = api.listOf(info['wardens']);
                        final invoices = api.listOf(statement['invoices']);
                        final photos = mediaUrls(hostel['media']);
                        List<String> strings(dynamic v) => v is List ? v.map((e) => e is Map ? '${e['name'] ?? e['label'] ?? e}' : '$e').toList() : const [];
                        final mess = hostel['mess_info'] is Map ? Map<String, dynamic>.from(hostel['mess_info'] as Map) : const <String, dynamic>{};
                        return ListView(
                          padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
                          children: [
                            if (info['hostel'] == null)
                              const FeatureCard(child: Text('Your child does not have an active hostel booking yet.'))
                            else ...[
                              if (photos.isNotEmpty) Padding(padding: const EdgeInsets.only(bottom: 12), child: PhotoCarousel(urls: photos, height: 190)),
                              FeatureCard(
                                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                                  Text('${hostel['name']}', style: GoogleFonts.dmSans(fontSize: 18, fontWeight: FontWeight.w800)),
                                  Text('${hostel['address'] ?? ''}, ${hostel['city'] ?? ''}', style: GoogleFonts.dmSans(color: FX.sub)),
                                  const SizedBox(height: 8),
                                  KeyValueRow('Room / bed', '${booking['room_number'] ?? 'Not assigned'} / ${booking['bed_number'] ?? '—'}'),
                                  KeyValueRow('Room type', titleCase(booking['room_type'])),
                                  KeyValueRow('Monthly rent', booking['monthly_rent'] == null ? '—' : _money(booking['monthly_rent'])),
                                  KeyValueRow('Stay', '${fmtDate(booking['check_in'])} → ${fmtDate(booking['check_out'])}'),
                                  KeyValueRow('Curfew', hostel['curfew_time'] != null ? '${hostel['curfew_time']}'.substring(0, 5) : (hostel['curfew_hour'] != null ? '${hostel['curfew_hour']}:00' : '—')),
                                  KeyValueRow('Meals', hostel['meal_included'] == true ? 'Included${hostel['food_type'] != null ? ' (${hostel['food_type']})' : ''}' : 'Not included'),
                                ]),
                              ),
                              const SectionTitle('Amenities & facilities'),
                              FeatureCard(
                                child: Wrap(
                                  spacing: 6,
                                  runSpacing: 6,
                                  children: [...strings(hostel['amenities']), ...strings(hostel['facilities'])]
                                      .toSet()
                                      .map((a) => Chip(avatar: const Icon(Icons.check_circle_outline, size: 16, color: FX.ok), label: Text(titleCase(a))))
                                      .toList(),
                                ),
                              ),
                              if (strings(hostel['rules']).isNotEmpty) ...[
                                const SectionTitle('House rules'),
                                FeatureCard(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: strings(hostel['rules']).map((r) => Text('• $r')).toList())),
                              ],
                              if (mess.isNotEmpty) ...[
                                const SectionTitle('Mess'),
                                FeatureCard(child: Text(mess.entries.map((e) => '${titleCase(e.key)}: ${e.value is List ? (e.value as List).join(', ') : e.value}').join('\n'))),
                              ],
                              const SectionTitle('Contacts'),
                              ...wardens.map((w) => FeatureCard(
                                    padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
                                    child: ListTile(
                                      contentPadding: EdgeInsets.zero,
                                      leading: const Icon(Icons.badge_rounded, color: FX.accent),
                                      title: Text('Warden ${w['name']}'),
                                      subtitle: Text('${w['phone'] ?? 'No phone'}'),
                                      trailing: w['phone'] == null ? null : IconButton(onPressed: () => launchUrl(Uri.parse('tel:${w['phone']}')), icon: const Icon(Icons.call_rounded, color: FX.ok)),
                                    ),
                                  )),
                              if (hostel['contact_phone'] != null)
                                FeatureCard(
                                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
                                  child: ListTile(
                                    contentPadding: EdgeInsets.zero,
                                    leading: const Icon(Icons.apartment_rounded, color: FX.accent),
                                    title: const Text('Hostel office'),
                                    subtitle: Text('${hostel['contact_phone']}'),
                                    trailing: IconButton(onPressed: () => launchUrl(Uri.parse('tel:${hostel['contact_phone']}')), icon: const Icon(Icons.call_rounded, color: FX.ok)),
                                  ),
                                ),
                            ],
                            SectionTitle(
                              'Rent statement',
                              trailing: invoices.isEmpty
                                  ? null
                                  : TextButton.icon(
                                      onPressed: () => _downloadStatement('${student['name'] ?? 'student'}', statement),
                                      icon: const Icon(Icons.download_rounded, size: 18),
                                      label: const Text('Download PDF'),
                                    ),
                            ),
                            if (invoices.isEmpty) const FeatureCard(child: Text('No rent invoices yet.')),
                            ...invoices.map((i) => FeatureCard(
                                  padding: const EdgeInsets.all(12),
                                  child: Row(children: [
                                    Expanded(
                                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                                        Text('${i['title'] ?? 'Hostel fee'} • ${fmtDate(i['billing_month'])}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                                        Text('Due ${fmtDate(i['due_date'])} • ${_money(i['amount'])} • remaining ${_money(i['remaining_amount'])}',
                                            style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                                      ]),
                                    ),
                                    StatusChip(i['status']?.toString() ?? 'pending', color: i['status'] == 'paid' ? FX.ok : null),
                                    if ((asDouble(i['paid_amount']) ?? 0) > 0)
                                      IconButton(
                                        tooltip: 'Download receipt',
                                        onPressed: () => _downloadReceipt('${student['name'] ?? 'student'}', i),
                                        icon: const Icon(Icons.receipt_long_rounded, color: FX.accent),
                                      ),
                                  ]),
                                )),
                          ],
                        );
                      },
                    ),
                  ),
                ]),
    );
  }
}
