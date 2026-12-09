import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import '../student_features/student_complaints_screen.dart' show TimelineEntry, EvidenceStrip;

const _priorityRank = {'urgent': 0, 'high': 1, 'medium': 2, 'low': 3};

/// W-1: complaint list with priority/category/status filters, sort and
/// metrics (average resolution time, open count, reopened, overdue).
class WardenComplaintCenterScreen extends StatefulWidget {
  const WardenComplaintCenterScreen({super.key});

  @override
  State<WardenComplaintCenterScreen> createState() => _WardenComplaintCenterScreenState();
}

class _WardenComplaintCenterScreenState extends State<WardenComplaintCenterScreen> {
  final _api = Api();
  final _key = GlobalKey<AsyncViewState<(List<Map<String, dynamic>>, Map<String, dynamic>)>>();
  String _status = 'active';
  String? _priority;
  String? _category;
  String _sort = 'priority';

  Future<(List<Map<String, dynamic>>, Map<String, dynamic>)> _load() async {
    final results = await Future.wait([
      _api.getWardenComplaints().then((r) => r.whereType<Map>().map((e) => Map<String, dynamic>.from(e)).toList()),
      _api.wardenComplaintMetrics(),
    ]);
    return (results[0] as List<Map<String, dynamic>>, results[1] as Map<String, dynamic>);
  }

  String _priorityOf(Map<String, dynamic> c) => (c['priority'] ?? c['severity'] ?? 'medium').toString().toLowerCase();

  List<Map<String, dynamic>> _apply(List<Map<String, dynamic>> items) {
    final out = items.where((c) {
      final s = c['status']?.toString();
      if (_status == 'active' && !(s == 'open' || s == 'in_progress')) return false;
      if (_status == 'reopened' && (asInt(c['reopen_count']) ?? 0) == 0) return false;
      if (_status == 'resolved' && !(s == 'resolved' || s == 'closed')) return false;
      if (_status == 'escalated' && c['escalated_at'] == null) return false;
      if (_priority != null && _priorityOf(c) != _priority) return false;
      if (_category != null && c['category'] != _category) return false;
      return true;
    }).toList();
    int byDate(Map<String, dynamic> a, Map<String, dynamic> b) => '${b['created_at']}'.compareTo('${a['created_at']}');
    switch (_sort) {
      case 'newest':
        out.sort(byDate);
      case 'oldest':
        out.sort((a, b) => byDate(b, a));
      case 'sla':
        out.sort((a, b) => '${a['sla_due_at'] ?? '9999'}'.compareTo('${b['sla_due_at'] ?? '9999'}'));
      default:
        out.sort((a, b) {
          final p = (_priorityRank[_priorityOf(a)] ?? 2).compareTo(_priorityRank[_priorityOf(b)] ?? 2);
          return p != 0 ? p : byDate(a, b);
        });
    }
    return out;
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Complaint centre',
      body: AsyncView<(List<Map<String, dynamic>>, Map<String, dynamic>)>(
        key: _key,
        loader: _load,
        builder: (context, data, reload) {
          final (all, metrics) = data;
          final categories = {for (final c in all) c['category']?.toString() ?? 'general'}.toList()..sort();
          final visible = _apply(all);
          final avg = asDouble(metrics['avg_resolution_hours']);
          return ListView(
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
            children: [
              Row(children: [
                Expanded(child: _metric('Open', '${metrics['open_count'] ?? 0}', Icons.inbox_rounded, FX.warn)),
                const SizedBox(width: 8),
                Expanded(child: _metric('Avg. resolution', avg == null ? '—' : '${avg.toStringAsFixed(1)} h', Icons.timer_outlined, FX.accent)),
              ]),
              const SizedBox(height: 8),
              Row(children: [
                Expanded(child: _metric('Overdue', '${metrics['overdue_count'] ?? 0}', Icons.alarm_rounded, FX.danger)),
                const SizedBox(width: 8),
                Expanded(child: _metric('Reopened', '${metrics['reopened_count'] ?? 0}', Icons.replay_rounded, FX.orange)),
              ]),
              const SizedBox(height: 10),
              SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                child: Row(children: [
                  for (final s in const [('active', 'Active'), ('reopened', 'Reopened'), ('escalated', 'Escalated'), ('resolved', 'Resolved'), ('all', 'All')])
                    Padding(
                      padding: const EdgeInsets.only(right: 8),
                      child: ChoiceChip(label: Text(s.$2), selected: _status == s.$1, onSelected: (_) => setState(() => _status = s.$1)),
                    ),
                ]),
              ),
              const SizedBox(height: 6),
              Row(children: [
                Expanded(
                  child: DropdownButtonFormField<String?>(
                    initialValue: _priority,
                    isDense: true,
                    decoration: const InputDecoration(labelText: 'Priority', isDense: true),
                    items: const [
                      DropdownMenuItem(value: null, child: Text('All')),
                      DropdownMenuItem(value: 'urgent', child: Text('Urgent')),
                      DropdownMenuItem(value: 'high', child: Text('High')),
                      DropdownMenuItem(value: 'medium', child: Text('Medium')),
                      DropdownMenuItem(value: 'low', child: Text('Low')),
                    ],
                    onChanged: (v) => setState(() => _priority = v),
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: DropdownButtonFormField<String?>(
                    initialValue: _category,
                    isDense: true,
                    decoration: const InputDecoration(labelText: 'Category', isDense: true),
                    items: [const DropdownMenuItem<String?>(value: null, child: Text('All')), ...categories.map((c) => DropdownMenuItem<String?>(value: c, child: Text(titleCase(c))))],
                    onChanged: (v) => setState(() => _category = v),
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: DropdownButtonFormField<String>(
                    initialValue: _sort,
                    isDense: true,
                    decoration: const InputDecoration(labelText: 'Sort', isDense: true),
                    items: const [
                      DropdownMenuItem(value: 'priority', child: Text('Priority')),
                      DropdownMenuItem(value: 'newest', child: Text('Newest')),
                      DropdownMenuItem(value: 'oldest', child: Text('Oldest')),
                      DropdownMenuItem(value: 'sla', child: Text('SLA due')),
                    ],
                    onChanged: (v) => setState(() => _sort = v ?? 'priority'),
                  ),
                ),
              ]),
              SectionTitle('${visible.length} complaint${visible.length == 1 ? '' : 's'}'),
              if (visible.isEmpty) const EmptyState(icon: Icons.task_alt_rounded, title: 'Nothing here', message: 'No complaints match these filters.'),
              ...visible.map((c) => FeatureCard(
                    onTap: () async {
                      await Navigator.push(context, MaterialPageRoute(builder: (_) => WardenComplaintDetailScreen(complaintId: asInt(c['id'])!, allComplaints: all)));
                      reload();
                    },
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Text('#${c['id']} • ${titleCase(c['category'])}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800)),
                      const SizedBox(height: 4),
                      Wrap(spacing: 6, children: [StatusChip(_priorityOf(c)), StatusChip(c['status']?.toString() ?? 'open')]),
                      const SizedBox(height: 6),
                      Text('${c['description'] ?? ''}', maxLines: 2, overflow: TextOverflow.ellipsis),
                      const SizedBox(height: 6),
                      Wrap(spacing: 10, children: [
                        Text('${c['student_name'] ?? ''}${c['room_number'] != null ? ' • Room ${c['room_number']}' : ''}', style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                        Text(fmtDate(c['created_at'], time: true), style: GoogleFonts.dmSans(fontSize: 12, color: FX.muted)),
                        if ((asInt(c['reopen_count']) ?? 0) > 0) Text('Reopened', style: GoogleFonts.dmSans(fontSize: 12, color: FX.orange, fontWeight: FontWeight.w700)),
                        if (c['escalated_at'] != null) Text('Escalated', style: GoogleFonts.dmSans(fontSize: 12, color: FX.purple, fontWeight: FontWeight.w700)),
                      ]),
                    ]),
                  )),
            ],
          );
        },
      ),
    );
  }

  Widget _metric(String label, String value, IconData icon, Color color) => Container(
        padding: const EdgeInsets.all(10),
        decoration: BoxDecoration(color: FX.card, borderRadius: BorderRadius.circular(14), border: Border.all(color: FX.border)),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Icon(icon, color: color, size: 18),
          const SizedBox(height: 4),
          Text(value, style: GoogleFonts.dmSans(fontSize: 18, fontWeight: FontWeight.w800)),
          Text(label, style: GoogleFonts.dmSans(fontSize: 11, color: FX.sub)),
        ]),
      );
}

/// W-1 detail: evidence photos, reply/comment, request clarification, start,
/// resolve, mark invalid/duplicate, investigation, escalate to owner, group
/// related complaints and resolve them together.
class WardenComplaintDetailScreen extends StatefulWidget {
  final int complaintId;
  final List<Map<String, dynamic>> allComplaints;
  const WardenComplaintDetailScreen({super.key, required this.complaintId, this.allComplaints = const []});

  @override
  State<WardenComplaintDetailScreen> createState() => _WardenComplaintDetailScreenState();
}

class _WardenComplaintDetailScreenState extends State<WardenComplaintDetailScreen> {
  final _api = Api();
  final _key = GlobalKey<AsyncViewState<Map<String, dynamic>>>();
  final _reply = TextEditingController();
  int get _id => widget.complaintId;

  @override
  void dispose() {
    _reply.dispose();
    super.dispose();
  }

  Future<void> _do(Future<void> Function() action, String success) async {
    final ok = await runAction(context, action, success: success);
    if (ok) _key.currentState?.reload();
  }

  Future<void> _sendReply({bool clarification = false}) async {
    final text = _reply.text.trim();
    if (text.isEmpty) {
      showSnack(context, clarification ? 'Type your question for the resident first.' : 'Type a reply first.');
      return;
    }
    await _do(() => _api.addComplaintComment(_id, text, clarification: clarification), clarification ? 'Clarification requested' : 'Reply sent');
    _reply.clear();
  }

  Future<(String, String)?> _resolutionDialog(String title) async {
    final summary = TextEditingController();
    final actions = TextEditingController();
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(title),
        content: SizedBox(width: 420, child: Column(mainAxisSize: MainAxisSize.min, children: [
          TextField(controller: summary, maxLines: 2, decoration: const InputDecoration(labelText: 'Resolution summary (shared with resident)')),
          const SizedBox(height: 8),
          TextField(controller: actions, maxLines: 3, decoration: const InputDecoration(labelText: 'Actions taken')),
        ])),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
          FilledButton(style: FilledButton.styleFrom(backgroundColor: FX.ok), onPressed: () => Navigator.pop(ctx, true), child: const Text('Resolve')),
        ],
      ),
    );
    if (ok != true || summary.text.trim().isEmpty || actions.text.trim().isEmpty) return null;
    return (summary.text.trim(), actions.text.trim());
  }

  Future<void> _resolve() async {
    final r = await _resolutionDialog('Resolve complaint');
    if (r == null) return;
    await _do(() => _api.wardenSetComplaintStatus(_id, 'resolved', summary: r.$1, actions: r.$2), 'Complaint resolved — resident asked to confirm');
  }

  Future<void> _resolveGroup(int count) async {
    final r = await _resolutionDialog('Resolve $count related complaints');
    if (r == null) return;
    await _do(() => _api.wardenResolveGroup(_id, summary: r.$1, actions: r.$2), 'Related group resolved');
  }

  Future<void> _markInvalid() async {
    final kind = await showDialog<String>(
      context: context,
      builder: (ctx) => SimpleDialog(title: const Text('Close as…'), children: [
        SimpleDialogOption(onPressed: () => Navigator.pop(ctx, 'invalid'), child: const Text('Invalid (not a genuine issue)')),
        SimpleDialogOption(onPressed: () => Navigator.pop(ctx, 'duplicate'), child: const Text('Duplicate of another complaint')),
      ]),
    );
    if (kind == null || !mounted) return;
    int? duplicateOf;
    if (kind == 'duplicate') {
      duplicateOf = await _pickOtherComplaint('Duplicate of which complaint?');
      if (duplicateOf == null) return;
    }
    if (!mounted) return;
    final reason = await promptText(context, title: kind == 'duplicate' ? 'Why is it a duplicate?' : 'Why is it invalid?', hint: 'Shared with the resident');
    if (reason == null) return;
    await _do(() => _api.wardenMarkInvalid(_id, kind: kind, reason: reason, duplicateOf: duplicateOf), kind == 'duplicate' ? 'Marked as duplicate' : 'Marked as invalid');
  }

  Future<int?> _pickOtherComplaint(String title) {
    final others = widget.allComplaints.where((c) => asInt(c['id']) != _id && (c['status'] == 'open' || c['status'] == 'in_progress')).toList();
    return showFeatureSheet<int>(
      context: context,
      backgroundColor: FX.sheet,
      builder: (ctx) => ListView(
        shrinkWrap: true,
        padding: const EdgeInsets.all(12),
        children: [
          Padding(padding: const EdgeInsets.all(8), child: Text(title, style: GoogleFonts.dmSans(fontSize: 16, fontWeight: FontWeight.w800))),
          if (others.isEmpty) const Padding(padding: EdgeInsets.all(12), child: Text('No other open complaints in your hostel.')),
          ...others.map((c) => ListTile(
                title: Text('#${c['id']} • ${titleCase(c['category'])}'),
                subtitle: Text('${c['description']}', maxLines: 2, overflow: TextOverflow.ellipsis),
                onTap: () => Navigator.pop(ctx, asInt(c['id'])),
              )),
        ],
      ),
    );
  }

  Future<void> _linkRelated() async {
    final primary = await _pickOtherComplaint('Group with which complaint? (it becomes the main one)');
    if (primary == null || !mounted) return;
    final reason = await promptText(context, title: 'Why are they related?', hint: 'e.g. Same water leak on floor 1', initial: 'Same underlying issue');
    if (reason == null) return;
    await _do(() => _api.wardenLinkRelated(_id, primary, reason), 'Grouped with complaint #$primary');
  }

  Future<void> _investigate() async {
    final findings = TextEditingController(), cause = TextEditingController(), immediate = TextEditingController(), prevent = TextEditingController();
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Investigation task'),
        content: SingleChildScrollView(
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            TextField(controller: findings, maxLines: 3, decoration: const InputDecoration(labelText: 'Findings *')),
            TextField(controller: cause, decoration: const InputDecoration(labelText: 'Root cause')),
            TextField(controller: immediate, decoration: const InputDecoration(labelText: 'Immediate actions')),
            TextField(controller: prevent, decoration: const InputDecoration(labelText: 'Preventive measures')),
          ]),
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
          FilledButton(style: FilledButton.styleFrom(backgroundColor: FX.button), onPressed: () => Navigator.pop(ctx, true), child: const Text('Save')),
        ],
      ),
    );
    if (ok != true || findings.text.trim().isEmpty) return;
    await _do(
      () => _api.wardenAddInvestigation(_id, findings: findings.text.trim(), rootCause: cause.text.trim(), immediateActions: immediate.text.trim(), preventiveMeasures: prevent.text.trim()),
      'Investigation recorded',
    );
  }

  Future<void> _escalate() async {
    final reason = await promptText(context, title: 'Escalate to owner', hint: 'What does the owner need to decide or fund?', confirm: 'Escalate');
    if (reason == null || !mounted) return;
    final urgent = await confirmDialog(context, title: 'Mark as urgent?', message: 'Urgent escalations are highlighted for the owner.', confirm: 'Urgent');
    await _do(() => _api.wardenEscalateComplaint(_id, reason: reason, urgency: urgent ? 'urgent' : 'high'), 'Escalated to the hostel owner');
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
          final status = c['status']?.toString() ?? 'open';
          final timeline = _api.listOf(data['timeline']);
          final evidence = _api.listOf(data['evidence']);
          final related = _api.listOf(data['related_links']);
          final asPrimary = related.where((l) => asInt(l['primary_complaint_id']) == _id).toList();
          final asSource = related.where((l) => asInt(l['source_complaint_id']) == _id).toList();
          final active = status == 'open' || status == 'in_progress';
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
                      Text('${c['student_name'] ?? ''}${c['room_number'] != null ? ' • Room ${c['room_number']}' : ''} • ${fmtDate(c['created_at'], time: true)}',
                          style: GoogleFonts.dmSans(color: FX.sub)),
                      const SizedBox(height: 8),
                      Wrap(spacing: 6, runSpacing: 6, children: [
                        StatusChip('${c['priority'] ?? c['severity'] ?? 'medium'} priority', color: statusColor((c['priority'] ?? c['severity'])?.toString())),
                        if (c['sla_due_at'] != null) StatusChip('SLA ${fmtDate(c['sla_due_at'], time: true)}', color: FX.sub),
                        if ((asInt(c['reopen_count']) ?? 0) > 0) const StatusChip('Reopened by resident', color: FX.orange),
                        if (data['escalation'] != null) const StatusChip('Escalated to owner', color: FX.purple),
                      ]),
                      if (c['reopen_reason'] != null) ...[
                        const SizedBox(height: 8),
                        Container(
                          width: double.infinity,
                          padding: const EdgeInsets.all(10),
                          decoration: BoxDecoration(color: FX.orange.withValues(alpha: 0.08), borderRadius: BorderRadius.circular(10)),
                          child: Text('Reopened because: ${c['reopen_reason']}'),
                        ),
                      ],
                    ]),
                  ),
                  if ((c['description'] ?? '').toString().trim().isNotEmpty)
                    _AiSuggestionCard(key: ValueKey('ai-$_id'), description: c['description'].toString()),
                  if (asPrimary.isNotEmpty || asSource.isNotEmpty)
                    FeatureCard(
                      color: FX.accent.withValues(alpha: 0.06),
                      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Text('Related group', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800)),
                        ...asPrimary.map((l) => Text('• #${l['source_complaint_id']} (${l['source_status']}): ${l['source_description'] ?? ''}', maxLines: 2, overflow: TextOverflow.ellipsis)),
                        ...asSource.map((l) => Text('Grouped under main complaint #${l['primary_complaint_id']} (${l['primary_status']})')),
                        if (asPrimary.isNotEmpty && active)
                          Padding(
                            padding: const EdgeInsets.only(top: 8),
                            child: FilledButton.icon(
                              style: FilledButton.styleFrom(backgroundColor: FX.ok),
                              onPressed: () => _resolveGroup(asPrimary.length + 1),
                              icon: const Icon(Icons.done_all_rounded),
                              label: Text('Resolve all ${asPrimary.length + 1} together'),
                            ),
                          ),
                      ]),
                    ),
                  SectionTitle('Evidence photos (${evidence.length})'),
                  if (evidence.isEmpty) const Text('No evidence uploaded.') else EvidenceStrip(evidence: evidence),
                  const SectionTitle('Actions'),
                  Wrap(spacing: 8, runSpacing: 8, children: [
                    if (status == 'open')
                      FilledButton.tonalIcon(onPressed: () => _do(() => _api.wardenSetComplaintStatus(_id, 'in_progress'), 'Marked in progress'), icon: const Icon(Icons.play_arrow_rounded), label: const Text('Start work')),
                    if (active) FilledButton.icon(style: FilledButton.styleFrom(backgroundColor: FX.ok), onPressed: _resolve, icon: const Icon(Icons.task_alt_rounded), label: const Text('Resolve')),
                    OutlinedButton.icon(onPressed: _investigate, icon: const Icon(Icons.search_rounded), label: const Text('Investigation')),
                    if (active && asSource.isEmpty) OutlinedButton.icon(onPressed: _linkRelated, icon: const Icon(Icons.link_rounded), label: const Text('Group related')),
                    if (data['escalation'] == null && status != 'closed') OutlinedButton.icon(onPressed: _escalate, icon: const Icon(Icons.trending_up_rounded), label: const Text('Escalate to owner')),
                    if (active)
                      OutlinedButton.icon(
                        style: OutlinedButton.styleFrom(foregroundColor: FX.danger),
                        onPressed: _markInvalid,
                        icon: const Icon(Icons.block_rounded),
                        label: const Text('Invalid / duplicate'),
                      ),
                  ]),
                  const SectionTitle('Conversation & history'),
                  ...timeline.map((t) => TimelineEntry(entry: t, currentRole: 'warden')),
                ],
              ),
            ),
            if (status != 'closed')
              SafeArea(
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(12, 4, 12, 10),
                  child: Column(mainAxisSize: MainAxisSize.min, children: [
                    TextField(controller: _reply, minLines: 1, maxLines: 3, decoration: const InputDecoration(hintText: 'Reply to the resident…')),
                    const SizedBox(height: 6),
                    Row(children: [
                      Expanded(child: OutlinedButton.icon(onPressed: () => _sendReply(clarification: true), icon: const Icon(Icons.help_outline_rounded, size: 18), label: const Text('Clarify'))),
                      const SizedBox(width: 8),
                      Expanded(child: FilledButton.icon(style: FilledButton.styleFrom(backgroundColor: FX.button), onPressed: _sendReply, icon: const Icon(Icons.send_rounded, size: 18), label: const Text('Send reply'))),
                    ]),
                  ]),
                ),
              ),
          ]);
        },
      ),
    );
  }
}

/// AI suggestion for the warden: runs the complaint text through the trained
/// complaint model (POST /api/warden/complaint-analysis) and shows the
/// suggested category, priority, confidence and next step. Advice only – the
/// warden still decides.
class _AiSuggestionCard extends StatefulWidget {
  final String description;
  const _AiSuggestionCard({super.key, required this.description});

  @override
  State<_AiSuggestionCard> createState() => _AiSuggestionCardState();
}

class _AiSuggestionCardState extends State<_AiSuggestionCard> {
  late Future<Map<String, dynamic>> _future;

  @override
  void initState() {
    super.initState();
    _future = Api().analyzeWardenComplaint(description: widget.description);
  }

  void _retry() => setState(() => _future = Api().analyzeWardenComplaint(description: widget.description));

  Widget _row(String label, String value, {Color? color}) => Padding(
        padding: const EdgeInsets.only(top: 6),
        child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          SizedBox(width: 118, child: Text(label, style: GoogleFonts.dmSans(color: FX.sub, fontSize: 13))),
          Expanded(child: Text(value, style: GoogleFonts.dmSans(color: color ?? FX.text, fontSize: 14, fontWeight: FontWeight.w600))),
        ]),
      );

  @override
  Widget build(BuildContext context) {
    return FeatureCard(
      child: FutureBuilder<Map<String, dynamic>>(
        future: _future,
        builder: (context, snap) {
          final header = Row(children: [
            const Icon(Icons.auto_awesome_rounded, color: FX.accent, size: 20),
            const SizedBox(width: 8),
            Expanded(child: Text('AI suggestion', style: GoogleFonts.dmSans(fontSize: 16, fontWeight: FontWeight.w800, color: FX.text))),
          ]);
          if (snap.connectionState != ConnectionState.done) {
            return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              header,
              const SizedBox(height: 10),
              Row(children: [
                const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2, color: FX.accent)),
                const SizedBox(width: 10),
                Text('Analysing the complaint…', style: GoogleFonts.dmSans(color: FX.sub)),
              ]),
            ]);
          }
          if (snap.hasError || snap.data == null) {
            final msg = snap.error.toString().replaceFirst(RegExp(r'^Exception:\s*'), '');
            return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              header,
              const SizedBox(height: 8),
              Text('No AI suggestion for this complaint. $msg', style: GoogleFonts.dmSans(color: FX.sub)),
              TextButton.icon(onPressed: _retry, icon: const Icon(Icons.refresh_rounded, size: 18), label: const Text('Try again')),
            ]);
          }
          final a = snap.data!;
          final conf = a['confidence'] is num ? (a['confidence'] as num).toDouble() : null;
          final review = a['requires_human_review'] == true;
          final priority = (a['priority'] ?? 'Medium').toString();
          return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            header,
            const SizedBox(height: 4),
            _row('Category', titleCase(a['category'])),
            _row('Priority', titleCase(priority), color: statusColor(priority.toLowerCase())),
            _row('Confidence', conf == null ? 'Not available' : '${(conf * 100).round()}%'),
            _row('Suggested action', (a['suggestion'] ?? '').toString()),
            const SizedBox(height: 10),
            Container(
              width: double.infinity,
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
              decoration: BoxDecoration(
                color: review ? FX.warnTint : FX.okTint,
                borderRadius: BorderRadius.circular(10),
              ),
              child: Row(children: [
                Icon(review ? Icons.visibility_rounded : Icons.check_circle_rounded, size: 18, color: review ? FX.warn : FX.ok),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    review ? 'Needs your review – the AI is not sure about this one.' : 'The AI is confident. Please still check before acting.',
                    style: GoogleFonts.dmSans(color: FX.text, fontSize: 13),
                  ),
                ),
              ]),
            ),
          ]);
        },
      ),
    );
  }
}
