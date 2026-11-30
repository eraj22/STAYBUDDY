import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:printing/printing.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../utils/file_upload.dart';
import '../../widgets/feature_ui.dart';

/// UC12: list of the student's complaints with their live status.
class StudentComplaintsScreen extends StatelessWidget {
  const StudentComplaintsScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'My complaints',
      body: AsyncView<List<Map<String, dynamic>>>(
        loader: () async => (await Api().getComplaints()).whereType<Map>().map((e) => Map<String, dynamic>.from(e)).toList().reversed.toList(),
        builder: (context, items, reload) {
          if (items.isEmpty) {
            return ListView(children: const [EmptyState(icon: Icons.inbox_outlined, title: 'No complaints yet', message: 'Complaints you submit from the hostel hub appear here.')]);
          }
          return ListView(
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
            children: items
                .map((c) => FeatureCard(
                      onTap: () async {
                        await Navigator.push(context, MaterialPageRoute(builder: (_) => StudentComplaintDetailScreen(complaintId: asInt(c['id'])!)));
                        reload();
                      },
                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Row(children: [
                          Expanded(child: Text('#${c['id']} • ${titleCase(c['category'])}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800))),
                          StatusChip(c['status']?.toString() ?? 'open'),
                        ]),
                        const SizedBox(height: 6),
                        Text('${c['description'] ?? ''}', maxLines: 2, overflow: TextOverflow.ellipsis),
                        const SizedBox(height: 6),
                        Text('Submitted ${fmtDate(c['created_at'], time: true)}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.muted)),
                      ]),
                    ))
                .toList(),
          );
        },
      ),
    );
  }
}

/// UC12: complaint thread with warden replies, comments, evidence,
/// satisfied / not satisfied (reopen) feedback and escalation.
class StudentComplaintDetailScreen extends StatefulWidget {
  final int complaintId;
  const StudentComplaintDetailScreen({super.key, required this.complaintId});

  @override
  State<StudentComplaintDetailScreen> createState() => _StudentComplaintDetailScreenState();
}

class _StudentComplaintDetailScreenState extends State<StudentComplaintDetailScreen> {
  final _api = Api();
  final _key = GlobalKey<AsyncViewState<Map<String, dynamic>>>();
  final _comment = TextEditingController();
  bool _sending = false;
  int get _id => widget.complaintId;

  @override
  void dispose() {
    _comment.dispose();
    super.dispose();
  }

  void _reload() => _key.currentState?.reload();

  Future<void> _send() async {
    final text = _comment.text.trim();
    if (text.isEmpty) return;
    setState(() => _sending = true);
    final ok = await runAction(context, () => _api.addComplaintComment(_id, text), success: 'Update sent to the warden');
    if (mounted) setState(() => _sending = false);
    if (ok) {
      _comment.clear();
      _reload();
    }
  }

  Future<void> _satisfied() async {
    int rating = 5;
    final comment = TextEditingController();
    final go = await showDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: const Text('Glad it\'s fixed!'),
          content: Column(mainAxisSize: MainAxisSize.min, children: [
            const Text('How satisfied are you with the resolution?'),
            Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: List.generate(
                5,
                (i) => IconButton(
                  onPressed: () => setLocal(() => rating = i + 1),
                  icon: Icon(i < rating ? Icons.star_rounded : Icons.star_border_rounded, color: FX.warn, size: 32),
                ),
              ),
            ),
            TextField(controller: comment, decoration: const InputDecoration(hintText: 'Comment (optional)')),
          ]),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
            FilledButton(style: FilledButton.styleFrom(backgroundColor: FX.ok), onPressed: () => Navigator.pop(ctx, true), child: const Text('Submit')),
          ],
        ),
      ),
    );
    if (go != true || !mounted) return;
    final ok = await runAction(context, () async {
      await _api.acceptComplaintResolution(_id);
      await _api.complaintFeedback(_id, rating, comment: comment.text.trim());
    }, success: 'Thanks! Complaint closed.');
    if (ok) _reload();
  }

  Future<void> _notSatisfied() async {
    final reason = await promptText(context, title: 'Not satisfied?', hint: 'Tell the warden what is still wrong', confirm: 'Reopen complaint');
    if (reason == null || !mounted) return;
    final ok = await runAction(context, () => _api.reopenComplaint(_id, reason), success: 'Complaint reopened');
    if (ok) _reload();
  }

  Future<void> _escalate() async {
    final reason = await promptText(context, title: 'Escalate to hostel owner', hint: 'Why does this need the owner\'s attention?', confirm: 'Escalate');
    if (reason == null || !mounted) return;
    final ok = await runAction(context, () => _api.escalateComplaint(_id, reason), success: 'Escalated to the hostel owner');
    if (ok) _reload();
  }

  Future<void> _addEvidence() async {
    try {
      final file = await pickPdfOrImage(title: 'Add photo or document');
      if (file == null || !mounted) return;
      final ok = await runAction(context, () => _api.uploadComplaintEvidence(_id, filename: file.name, contentType: file.contentType, base64: file.base64), success: 'Evidence added');
      if (ok) _reload();
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
    }
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Complaint #$_id',
      body: AsyncView<Map<String, dynamic>>(
        key: _key,
        loader: () => _api.complaintThread(_id),
        builder: (context, data, reload) {
          final c = _api.mapOf(data['complaint']);
          final timeline = _api.listOf(data['timeline']);
          final evidence = _api.listOf(data['evidence']);
          final feedback = data['feedback'] is Map ? _api.mapOf(data['feedback']) : null;
          final status = c['status']?.toString() ?? 'open';
          final canReopen = data['can_reopen'] == true;
          final escalated = data['escalation'] != null;
          return Column(children: [
            Expanded(
              child: ListView(
                padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
                children: [
                  FeatureCard(
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Row(children: [
                        Expanded(child: Text(titleCase(c['category']), style: GoogleFonts.dmSans(fontSize: 18, fontWeight: FontWeight.w800))),
                        StatusChip(status),
                      ]),
                      const SizedBox(height: 4),
                      Text('${c['hostel_name'] ?? ''}${c['room_number'] != null ? ' • Room ${c['room_number']}' : ''}', style: GoogleFonts.dmSans(color: FX.sub)),
                      const SizedBox(height: 8),
                      Wrap(spacing: 6, runSpacing: 6, children: [
                        StatusChip('${c['severity'] ?? 'medium'} severity', color: statusColor(c['severity']?.toString())),
                        if (c['priority'] != null) StatusChip('${c['priority']} priority', color: statusColor(c['priority']?.toString())),
                        if (escalated) StatusChip('Escalated to owner', color: FX.purple),
                        if ((asInt(c['reopen_count']) ?? 0) > 0) const StatusChip('Reopened', color: FX.orange),
                      ]),
                    ]),
                  ),
                  if (status == 'resolved')
                    FeatureCard(
                      color: FX.okTint,
                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Text('The warden marked this as resolved', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800)),
                        const SizedBox(height: 4),
                        Text(
                          canReopen
                              ? 'Is the problem fixed? You can reopen it until ${fmtDate(data['reopen_deadline'], time: true)}.'
                              : 'Let us know if you are satisfied with the resolution.',
                        ),
                        const SizedBox(height: 10),
                        SizedBox(
                          width: double.infinity,
                          child: FilledButton.icon(
                            style: FilledButton.styleFrom(backgroundColor: FX.ok),
                            onPressed: _satisfied,
                            icon: const Icon(Icons.thumb_up_alt_outlined),
                            label: const Text('Satisfied'),
                          ),
                        ),
                        const SizedBox(height: 8),
                        SizedBox(
                          width: double.infinity,
                          child: OutlinedButton.icon(
                            onPressed: canReopen ? _notSatisfied : null,
                            icon: const Icon(Icons.thumb_down_alt_outlined),
                            label: const Text('Not satisfied — reopen'),
                          ),
                        ),
                      ]),
                    ),
                  if (feedback != null)
                    FeatureCard(
                      child: Row(children: [
                        ...List.generate(5, (i) => Icon(i < (asInt(feedback['rating']) ?? 0) ? Icons.star_rounded : Icons.star_border_rounded, color: FX.warn, size: 20)),
                        const SizedBox(width: 8),
                        Expanded(child: Text(feedback['comment']?.toString() ?? 'Your feedback was recorded.')),
                      ]),
                    ),
                  SectionTitle('Evidence (${evidence.length})', trailing: status == 'closed' ? null : TextButton.icon(onPressed: _addEvidence, icon: const Icon(Icons.add_a_photo_outlined, size: 18), label: const Text('Add'))),
                  if (evidence.isNotEmpty) EvidenceStrip(evidence: evidence),
                  const SectionTitle('Updates'),
                  ...timeline.map((t) => TimelineEntry(entry: t, currentRole: 'student')),
                  if (!escalated && status != 'closed')
                    Align(
                      alignment: Alignment.centerLeft,
                      child: TextButton.icon(
                        onPressed: _escalate,
                        style: TextButton.styleFrom(foregroundColor: FX.purple),
                        icon: const Icon(Icons.trending_up_rounded),
                        label: const Text('Not getting a response? Escalate to owner'),
                      ),
                    ),
                ],
              ),
            ),
            if (status != 'closed')
              SafeArea(
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(12, 4, 12, 10),
                  child: Row(children: [
                    Expanded(
                      child: TextField(
                        controller: _comment,
                        minLines: 1,
                        maxLines: 3,
                        decoration: const InputDecoration(hintText: 'Add an update or reply to the warden'),
                      ),
                    ),
                    const SizedBox(width: 8),
                    IconButton.filled(
                      style: IconButton.styleFrom(backgroundColor: FX.button),
                      onPressed: _sending ? null : _send,
                      icon: const Icon(Icons.send_rounded),
                    ),
                  ]),
                ),
              ),
          ]);
        },
      ),
    );
  }
}

/// One entry in a complaint timeline, used by student and warden screens.
class TimelineEntry extends StatelessWidget {
  final Map<String, dynamic> entry;
  final String currentRole;
  const TimelineEntry({super.key, required this.entry, required this.currentRole});

  @override
  Widget build(BuildContext context) {
    final type = entry['type']?.toString() ?? '';
    final role = entry['actor_role']?.toString() ?? '';
    final staff = role == 'warden' || role == 'owner' || role == 'admin';
    final icon = switch (type) {
      'created' => Icons.flag_rounded,
      'status' => Icons.swap_horiz_rounded,
      'comment' => staff ? Icons.support_agent_rounded : Icons.chat_bubble_outline_rounded,
      'clarification_requested' => Icons.help_outline_rounded,
      'resolution' => Icons.task_alt_rounded,
      'investigation' => Icons.search_rounded,
      'student_escalated' || 'owner_escalated' => Icons.trending_up_rounded,
      'related_to_primary' => Icons.link_rounded,
      'marked_invalid' || 'marked_duplicate' => Icons.block_rounded,
      _ => Icons.circle_outlined,
    };
    final label = switch (type) {
      'created' => 'Complaint submitted',
      'status' => 'Status update',
      'comment' => staff ? 'Reply from ${titleCase(role)}' : 'Resident update',
      'clarification_requested' => 'Clarification requested',
      'resolution' => 'Resolution',
      'investigation' => 'Investigation notes',
      _ => titleCase(type),
    };
    final details = entry['details'] is Map ? Map<String, dynamic>.from(entry['details'] as Map) : const <String, dynamic>{};
    final highlight = staff && (type == 'comment' || type == 'clarification_requested' || type == 'resolution');
    return Container(
      margin: const EdgeInsets.only(bottom: 10),
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: highlight ? FX.accent.withValues(alpha: 0.07) : FX.card,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: type == 'clarification_requested' ? FX.warn : FX.border),
      ),
      child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Icon(icon, size: 20, color: highlight ? FX.accent : FX.sub),
        const SizedBox(width: 10),
        Expanded(
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text(label, style: GoogleFonts.dmSans(fontWeight: FontWeight.w700, fontSize: 13)),
            if ((entry['text'] ?? '').toString().isNotEmpty) Padding(padding: const EdgeInsets.only(top: 3), child: Text(entry['text'].toString())),
            if (type == 'resolution' && details['actions_taken'] != null) Text('Actions: ${details['actions_taken']}', style: GoogleFonts.dmSans(fontSize: 12.5)),
            if (type == 'investigation' && details['root_cause'] != null) Text('Root cause: ${details['root_cause']}', style: GoogleFonts.dmSans(fontSize: 12.5)),
            const SizedBox(height: 3),
            Text('${entry['actor_name'] ?? 'System'} • ${fmtDate(entry['at'], time: true)}', style: GoogleFonts.dmSans(fontSize: 11.5, color: FX.muted)),
          ]),
        ),
      ]),
    );
  }
}

/// Horizontal list of complaint evidence with preview / download.
class EvidenceStrip extends StatelessWidget {
  final List<Map<String, dynamic>> evidence;
  const EvidenceStrip({super.key, required this.evidence});

  Future<void> _open(BuildContext context, Map<String, dynamic> e) async {
    try {
      final bytes = await Api().downloadComplaintEvidence(asInt(e['id'])!);
      if (!context.mounted) return;
      if ((e['content_type'] ?? '').toString().startsWith('image/')) {
        await showDialog(
          context: context,
          builder: (ctx) => Dialog(
            child: Column(mainAxisSize: MainAxisSize.min, children: [
              Flexible(child: InteractiveViewer(child: Image.memory(bytes))),
              TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Close')),
            ]),
          ),
        );
      } else {
        await Printing.sharePdf(bytes: bytes, filename: e['original_filename']?.toString() ?? 'evidence.pdf');
      }
    } catch (err) {
      if (context.mounted) showSnack(context, errorText(err), error: true);
    }
  }

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: 92,
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        itemCount: evidence.length,
        separatorBuilder: (_, _) => const SizedBox(width: 8),
        itemBuilder: (context, i) {
          final e = evidence[i];
          final image = (e['content_type'] ?? '').toString().startsWith('image/');
          return InkWell(
            onTap: () => _open(context, e),
            borderRadius: BorderRadius.circular(12),
            child: Container(
              width: 110,
              padding: const EdgeInsets.all(8),
              decoration: BoxDecoration(color: FX.card, borderRadius: BorderRadius.circular(12), border: Border.all(color: FX.border)),
              child: Column(mainAxisAlignment: MainAxisAlignment.center, children: [
                Icon(image ? Icons.image_rounded : Icons.picture_as_pdf_rounded, color: FX.accent, size: 30),
                const SizedBox(height: 4),
                Text('${e['original_filename']}', maxLines: 2, overflow: TextOverflow.ellipsis, textAlign: TextAlign.center, style: GoogleFonts.dmSans(fontSize: 11)),
              ]),
            ),
          );
        },
      ),
    );
  }
}

// Kept for callers that need to encode bytes for evidence uploads.
String encodeBase64(List<int> bytes) => base64Encode(bytes);
