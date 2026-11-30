import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../utils/file_upload.dart';
import '../../widgets/feature_ui.dart';

/// UC11 booking step: upload the documents the hostel requires (CNIC,
/// student card, photo...). No payment is collected here.
class BookingDocumentsScreen extends StatefulWidget {
  final int bookingId;
  final int hostelId;
  final String hostelName;
  const BookingDocumentsScreen({super.key, required this.bookingId, required this.hostelId, this.hostelName = 'Hostel'});

  @override
  State<BookingDocumentsScreen> createState() => _BookingDocumentsScreenState();
}

class _BookingDocumentsScreenState extends State<BookingDocumentsScreen> {
  final _key = GlobalKey<AsyncViewState<(List<Map<String, dynamic>>, List<Map<String, dynamic>>)>>();
  String? _uploading;

  Future<(List<Map<String, dynamic>>, List<Map<String, dynamic>>)> _load() async {
    final api = Api();
    final results = await Future.wait([api.bookingDocumentRequirements(widget.hostelId), api.bookingDocuments(widget.bookingId)]);
    return (results[0], results[1]);
  }

  Future<void> _upload(Map<String, dynamic> requirement) async {
    final code = requirement['document_code'].toString();
    try {
      final file = await pickPdfOrImage(title: 'Choose ${requirement['label']}');
      if (file == null) return;
      setState(() => _uploading = code);
      await Api().uploadBookingDocument(widget.bookingId, documentCode: code, filename: file.name, contentType: file.contentType, base64: file.base64);
      if (mounted) showSnack(context, '${requirement['label']} uploaded');
      _key.currentState?.reload();
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
    } finally {
      if (mounted) setState(() => _uploading = null);
    }
  }

  Future<void> _remove(Map<String, dynamic> doc) async {
    final ok = await confirmDialog(context, title: 'Remove document?', message: doc['original_filename']?.toString(), confirm: 'Remove', destructive: true);
    if (!ok || !mounted) return;
    final done = await runAction(context, () => Api().deleteBookingDocument(widget.bookingId, asInt(doc['id'])!), success: 'Document removed');
    if (done) _key.currentState?.reload();
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Booking documents',
      body: AsyncView<(List<Map<String, dynamic>>, List<Map<String, dynamic>>)>(
        key: _key,
        loader: _load,
        builder: (context, data, reload) {
          final (requirements, documents) = data;
          final byCode = <String, Map<String, dynamic>>{};
          for (final d in documents) {
            if (d['deleted_at'] == null) byCode[d['document_code'].toString()] = d;
          }
          final requiredCount = requirements.where((r) => r['required'] == true).length;
          final doneCount = requirements.where((r) => r['required'] == true && byCode.containsKey(r['document_code'].toString())).length;
          return ListView(
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
            children: [
              FeatureCard(
                color: FX.accent.withValues(alpha: 0.06),
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Text(widget.hostelName, style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 16)),
                  const SizedBox(height: 4),
                  Text('Booking #${widget.bookingId} • $doneCount of $requiredCount required documents uploaded',
                      style: GoogleFonts.dmSans(color: FX.sub)),
                  const SizedBox(height: 10),
                  LinearProgressIndicator(
                    value: requiredCount == 0 ? 1 : doneCount / requiredCount,
                    color: FX.accent,
                    backgroundColor: FX.surface,
                    minHeight: 6,
                    borderRadius: BorderRadius.circular(6),
                  ),
                  const SizedBox(height: 8),
                  Text('PDF, JPG or PNG up to 5 MB. The warden reviews each document before your booking is confirmed.',
                      style: GoogleFonts.dmSans(fontSize: 12, color: FX.muted)),
                ]),
              ),
              if (requirements.isEmpty)
                const EmptyState(icon: Icons.task_alt_rounded, title: 'No documents required', message: 'This hostel has not configured any booking documents.'),
              ...requirements.map((r) {
                final code = r['document_code'].toString();
                final doc = byCode[code];
                final status = doc?['status']?.toString() ?? (doc == null ? 'missing' : 'pending');
                return FeatureCard(
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    Row(children: [
                      Icon(doc == null ? Icons.upload_file_rounded : Icons.description_rounded, color: FX.accent),
                      const SizedBox(width: 10),
                      Expanded(
                        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                          Text('${r['label']}${r['required'] == true ? ' *' : ''}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                          if (doc != null)
                            Text('${doc['original_filename']} • ${fmtDate(doc['created_at'])}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                        ]),
                      ),
                      StatusChip(status, color: doc == null ? FX.muted : null),
                    ]),
                    if ((doc?['review_note'] ?? '').toString().isNotEmpty)
                      Padding(padding: const EdgeInsets.only(top: 6), child: Text('Warden: ${doc!['review_note']}', style: GoogleFonts.dmSans(fontSize: 12.5))),
                    const SizedBox(height: 6),
                    Row(children: [
                      if (status != 'accepted')
                        FilledButton.tonalIcon(
                          onPressed: _uploading == null ? () => _upload(r) : null,
                          icon: _uploading == code
                              ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2))
                              : const Icon(Icons.cloud_upload_outlined, size: 18),
                          label: Text(doc == null ? 'Upload' : 'Replace'),
                        ),
                      if (doc != null && status != 'accepted')
                        TextButton(onPressed: () => _remove(doc), style: TextButton.styleFrom(foregroundColor: FX.danger), child: const Text('Remove')),
                    ]),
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
