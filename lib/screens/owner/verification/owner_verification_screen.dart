import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../api.dart';
import '../../../utils/file_upload.dart';
import '../../../widgets/feature_ui.dart';

String _statusText(String status) => switch (status) {
      'submitted' => 'Waiting for admin review',
      'more_information_requested' => 'Admin needs more information',
      'inspection_scheduled' => 'Field inspection scheduled',
      'provisional' => 'Provisionally approved — visible to students',
      'conditionally_approved' => 'Approved with conditions — visible to students',
      'approved' => 'Approved — visible to students',
      'rejected' => 'Rejected',
      'draft' => 'Draft — not submitted yet',
      _ => titleCase(status),
    };

/// Owner side of hostel verification (A-1): status of each registration,
/// decision reasons, information requests, conditions and inspections.
class OwnerVerificationScreen extends StatelessWidget {
  const OwnerVerificationScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final api = Api();
    return FeatureScaffold(
      title: 'Hostel verification',
      body: AsyncView<List<Map<String, dynamic>>>(
        loader: () async => api.listOf(await api.getJson('/api/owner/verification-overview'), 'applications'),
        builder: (context, apps, reload) {
          if (apps.isEmpty) {
            return ListView(children: const [
              EmptyState(icon: Icons.verified_outlined, title: 'No registrations yet', message: 'When you register a hostel it is reviewed by StayBuddy before students can see it.'),
            ]);
          }
          return ListView(
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 30),
            children: apps.map((a) {
              final status = a['status']?.toString() ?? 'submitted';
              final photos = mediaUrls(a['media']);
              final needsAction = (asInt(a['open_requests']) ?? 0) > 0 || (asInt(a['open_conditions']) ?? 0) > 0;
              return FeatureCard(
                onTap: () async {
                  await Navigator.push(context, MaterialPageRoute(builder: (_) => OwnerVerificationDetailScreen(applicationId: asInt(a['id'])!)));
                  reload();
                },
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Row(children: [
                    NetworkPhoto(photos.isEmpty ? null : photos.first, width: 64, height: 64),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Text('${a['hostel_name'] ?? 'Hostel'}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 15, color: Colors.white)),
                        Text('${a['area'] ?? ''}${a['area'] != null ? ', ' : ''}${a['city'] ?? ''}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                        const SizedBox(height: 6),
                        StatusChip(status),
                      ]),
                    ),
                    const Icon(Icons.chevron_right_rounded, color: FX.sub),
                  ]),
                  const SizedBox(height: 8),
                  Text(_statusText(status), style: GoogleFonts.dmSans(fontSize: 12.5, color: Colors.white)),
                  if ((a['decision_reason'] ?? '').toString().isNotEmpty)
                    Text('Reason: ${a['decision_reason']}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                  if (needsAction)
                    Padding(
                      padding: const EdgeInsets.only(top: 6),
                      child: Row(children: [
                        const Icon(Icons.error_outline_rounded, color: FX.warn, size: 16),
                        const SizedBox(width: 6),
                        Text(
                          [
                            if ((asInt(a['open_requests']) ?? 0) > 0) '${a['open_requests']} information request(s)',
                            if ((asInt(a['open_conditions']) ?? 0) > 0) '${a['open_conditions']} condition(s) to complete',
                          ].join(' • '),
                          style: GoogleFonts.dmSans(fontSize: 12, color: FX.warn, fontWeight: FontWeight.w700),
                        ),
                      ]),
                    ),
                  if (a['next_inspection'] != null)
                    Text('Inspection: ${fmtDate(a['next_inspection'], time: true)}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.info)),
                ]),
              );
            }).toList(),
          );
        },
      ),
    );
  }
}

class OwnerVerificationDetailScreen extends StatefulWidget {
  final int applicationId;
  const OwnerVerificationDetailScreen({super.key, required this.applicationId});

  @override
  State<OwnerVerificationDetailScreen> createState() => _OwnerVerificationDetailScreenState();
}

class _OwnerVerificationDetailScreenState extends State<OwnerVerificationDetailScreen> {
  final _api = Api();
  final _key = GlobalKey<AsyncViewState<Map<String, dynamic>>>();
  int get _id => widget.applicationId;
  String get _base => '/api/owner/verification-applications/$_id';

  void _reload() => _key.currentState?.reload();

  /// Uploads a PDF/JPG/PNG to the application; returns the new document id.
  Future<int?> _upload(String documentType) async {
    try {
      final file = await pickPdfOrImage(title: 'Choose ${titleCase(documentType)}');
      if (file == null) return null;
      final result = _api.mapOf(await _api.postJson('$_base/documents', {
        'document_type': documentType,
        'filename': file.name,
        'content_type': file.contentType,
        'content_base64': file.base64,
      }));
      final doc = _api.mapOf(result['document']);
      if (mounted) showSnack(context, '${file.name} uploaded');
      return asInt(doc['id']);
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
      return null;
    }
  }

  Future<void> _uploadDocument() async {
    final type = await showDialog<String>(
      context: context,
      builder: (ctx) => SimpleDialog(
        title: const Text('Which document?'),
        children: ['ownership_deed', 'lease_agreement', 'owner_cnic', 'fire_safety_certificate', 'building_approval', 'other']
            .map((t) => SimpleDialogOption(onPressed: () => Navigator.pop(ctx, t), child: Text(titleCase(t))))
            .toList(),
      ),
    );
    if (type == null) return;
    final id = await _upload(type);
    if (id != null) _reload();
  }

  Future<void> _respond(Map<String, dynamic> request) async {
    final note = await promptText(context, title: 'Reply to StayBuddy', hint: 'Explain what you are providing', confirm: 'Send reply', maxLines: 4);
    if (note == null || !mounted) return;
    final ok = await runAction(context, () => _api.postJson('$_base/information-requests/${request['id']}/respond', {'response_note': note}), success: 'Reply sent');
    if (ok) _reload();
  }

  Future<void> _conditionEvidence(Map<String, dynamic> condition) async {
    final docId = await _upload('condition_evidence');
    if (docId == null || !mounted) return;
    final note = await promptText(context, title: 'Note for the admin', hint: 'Optional note about this evidence', required: false, confirm: 'Submit evidence');
    if (!mounted) return;
    final ok = await runAction(context, () => _api.postJson('$_base/conditions/${condition['id']}/evidence', {'document_id': docId, 'note': note ?? ''}), success: 'Evidence submitted for review');
    if (ok) _reload();
  }

  Future<void> _resubmit() async {
    final ok = await runAction(context, () => _api.postJson('$_base/submit'), success: 'Sent back to StayBuddy for review');
    if (ok) _reload();
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Verification #$_id',
      body: AsyncView<Map<String, dynamic>>(
        key: _key,
        loader: () async => _api.mapOf(await _api.getJson('$_base/overview')),
        builder: (context, data, reload) {
          final app = _api.mapOf(data['application']);
          final hostel = _api.mapOf(data['hostel']);
          final status = app['status']?.toString() ?? 'submitted';
          final docs = _api.listOf(data['documents']);
          final checklist = _api.listOf(data['checklist']);
          final requests = _api.listOf(data['information_requests']);
          final conditions = _api.listOf(data['conditions']);
          final evidence = _api.listOf(data['condition_evidence']);
          final inspections = _api.listOf(data['inspections']);
          final events = _api.listOf(data['events']);
          final canUpload = ['draft', 'more_information_requested', 'conditionally_approved'].contains(status);
          final reason = events.where((e) => '${e['event_type']}'.startsWith('decision_')).map((e) => e['details'] is Map ? e['details']['reason'] : null).firstWhere((r) => r != null, orElse: () => null);
          return ListView(
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 30),
            children: [
              FeatureCard(
                color: status == 'rejected' ? FX.dangerTint : (['approved', 'conditionally_approved', 'provisional'].contains(status) ? FX.okTint : FX.cardAlt),
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Row(children: [
                    Expanded(child: Text('${hostel['name'] ?? 'Hostel'}', style: GoogleFonts.dmSans(fontSize: 17, fontWeight: FontWeight.w800, color: Colors.white))),
                    StatusChip(status),
                  ]),
                  const SizedBox(height: 6),
                  Text(_statusText(status), style: GoogleFonts.dmSans(color: Colors.white)),
                  if (reason != null) Padding(padding: const EdgeInsets.only(top: 4), child: Text('Admin note: $reason', style: GoogleFonts.dmSans(color: FX.sub))),
                  Text('Submitted ${fmtDate(app['submitted_at'] ?? app['created_at'], time: true)}', style: GoogleFonts.dmSans(fontSize: 11.5, color: FX.muted)),
                  if (status == 'more_information_requested' && requests.every((r) => r['status'] != 'open'))
                    Padding(
                      padding: const EdgeInsets.only(top: 10),
                      child: FilledButton.icon(onPressed: _resubmit, icon: const Icon(Icons.send_rounded), label: const Text('Send back for review')),
                    ),
                ]),
              ),
              if (requests.isNotEmpty) ...[
                const SectionTitle('Information requested'),
                ...requests.map((r) => FeatureCard(
                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Row(children: [
                          Expanded(child: Text('${r['details']}', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w600))),
                          StatusChip('${r['status']}'),
                        ]),
                        Text('Due ${fmtDate(r['due_at'])}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                        if (r['response_note'] != null) Text('Your reply: ${r['response_note']}', style: GoogleFonts.dmSans(fontSize: 12.5, color: FX.accent)),
                        if (r['status'] == 'open')
                          Wrap(spacing: 6, children: [
                            TextButton.icon(onPressed: _uploadDocument, icon: const Icon(Icons.upload_file_rounded, size: 18), label: const Text('Upload document')),
                            FilledButton.icon(onPressed: () => _respond(r), icon: const Icon(Icons.reply_rounded, size: 18), label: const Text('Reply')),
                          ]),
                      ]),
                    )),
              ],
              if (conditions.isNotEmpty) ...[
                const SectionTitle('Approval conditions'),
                ...conditions.map((c) {
                  final submitted = evidence.where((e) => asInt(e['condition_id']) == asInt(c['id'])).toList();
                  final open = ['open', 'overdue'].contains(c['status']);
                  return FeatureCard(
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Row(children: [
                        Expanded(child: Text('${c['requirement']}', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w600))),
                        StatusChip('${c['status']}'),
                      ]),
                      Text('Complete by ${fmtDate(c['due_at'])}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                      if (submitted.isNotEmpty) Text('${submitted.length} evidence file(s) submitted — waiting for admin review', style: GoogleFonts.dmSans(fontSize: 12, color: FX.accent)),
                      if (open)
                        Align(
                          alignment: Alignment.centerLeft,
                          child: TextButton.icon(onPressed: () => _conditionEvidence(c), icon: const Icon(Icons.add_a_photo_outlined, size: 18), label: const Text('Upload proof')),
                        ),
                    ]),
                  );
                }),
              ],
              if (inspections.isNotEmpty) ...[
                const SectionTitle('Field inspection'),
                ...inspections.map((i) => FeatureCard(
                      child: Row(children: [
                        const Icon(Icons.event_rounded, color: FX.accent),
                        const SizedBox(width: 10),
                        Expanded(
                          child: Text(
                            '${fmtDate(i['scheduled_for'], time: true)}\nAreas: ${(i['scope'] is List) ? (i['scope'] as List).map(titleCase).join(', ') : 'General'}',
                            style: GoogleFonts.dmSans(color: Colors.white),
                          ),
                        ),
                        StatusChip(i['outcome']?.toString() ?? 'scheduled'),
                      ]),
                    )),
              ],
              SectionTitle('Documents (${docs.length})', trailing: canUpload ? TextButton.icon(onPressed: _uploadDocument, icon: const Icon(Icons.add, size: 18), label: const Text('Add')) : null),
              if (docs.isEmpty) const FeatureCard(child: Text('No documents uploaded.')),
              ...docs.map((d) => FeatureCard(
                    padding: const EdgeInsets.all(12),
                    child: Row(children: [
                      Icon('${d['content_type']}'.contains('pdf') ? Icons.picture_as_pdf_rounded : Icons.image_rounded, color: FX.accent),
                      const SizedBox(width: 10),
                      Expanded(
                        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                          Text(titleCase(d['document_type']), style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w700)),
                          Text('${d['original_filename'] ?? ''}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                          if ((d['review_note'] ?? '').toString().isNotEmpty) Text('Admin: ${d['review_note']}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.warn)),
                        ]),
                      ),
                      StatusChip(d['verification_status']?.toString() ?? 'pending'),
                    ]),
                  )),
              SectionTitle('Checklist (${checklist.where((c) => c['status'] == 'passed' || c['status'] == 'waived').length}/${checklist.length})'),
              FeatureCard(
                child: Column(
                  children: checklist
                      .map((c) => Padding(
                            padding: const EdgeInsets.symmetric(vertical: 4),
                            child: Row(children: [
                              Icon(
                                c['status'] == 'passed' || c['status'] == 'waived'
                                    ? Icons.check_circle_rounded
                                    : c['status'] == 'failed'
                                        ? Icons.cancel_rounded
                                        : Icons.radio_button_unchecked_rounded,
                                color: statusColor(c['status']?.toString()),
                                size: 18,
                              ),
                              const SizedBox(width: 8),
                              Expanded(child: Text('${c['label']}', style: GoogleFonts.dmSans(fontSize: 12.5, color: Colors.white))),
                            ]),
                          ))
                      .toList(),
                ),
              ),
            ],
          );
        },
      ),
    );
  }
}
