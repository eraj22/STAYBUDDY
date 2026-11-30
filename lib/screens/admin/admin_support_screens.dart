import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';

/// Chatbot conversations escalated to a human (A-1 support).
class AdminEscalationsView extends StatefulWidget {
  const AdminEscalationsView({super.key});

  @override
  State<AdminEscalationsView> createState() => _AdminEscalationsViewState();
}

class _AdminEscalationsViewState extends State<AdminEscalationsView> {
  String? _status = 'open';
  final _key = GlobalKey<AsyncViewState<List<Map<String, dynamic>>>>();

  @override
  Widget build(BuildContext context) {
    return Column(children: [
      SizedBox(
        height: 48,
        child: ListView(
          scrollDirection: Axis.horizontal,
          padding: const EdgeInsets.symmetric(horizontal: 16),
          children: {'Open': 'open', 'In progress': 'in_progress', 'Resolved': 'resolved', 'All': null}
              .entries
              .map((e) => Padding(
                    padding: const EdgeInsets.only(right: 8),
                    child: ChoiceChip(
                      label: Text(e.key),
                      selected: _status == e.value,
                      onSelected: (_) {
                        setState(() => _status = e.value);
                        _key.currentState?.reload();
                      },
                    ),
                  ))
              .toList(),
        ),
      ),
      Expanded(
        child: AsyncView<List<Map<String, dynamic>>>(
          key: _key,
          loader: () => Api().adminChatEscalations(status: _status),
          builder: (context, items, reload) {
            if (items.isEmpty) {
              return ListView(children: const [EmptyState(icon: Icons.support_agent_rounded, title: 'No escalations', message: 'Chatbot hand-offs to a human appear here.')]);
            }
            return ListView(
              padding: const EdgeInsets.fromLTRB(16, 4, 16, 24),
              children: items
                  .map((e) => FeatureCard(
                        onTap: () async {
                          await Navigator.push(context, MaterialPageRoute(builder: (_) => AdminEscalationDetailScreen(escalation: e)));
                          reload();
                        },
                        child: Row(children: [
                          const CircleAvatar(backgroundColor: FX.surface, child: Icon(Icons.person_outline, color: FX.accent)),
                          const SizedBox(width: 12),
                          Expanded(
                            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                              Text('${e['user_name'] ?? 'User'} (${titleCase(e['user_role'])})', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                              Text(e['reason']?.toString() ?? e['summary']?.toString() ?? 'Escalated conversation',
                                  maxLines: 2, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(fontSize: 12.5, color: FX.sub)),
                              Text(fmtDate(e['created_at'], time: true), style: GoogleFonts.dmSans(fontSize: 11.5, color: FX.muted)),
                            ]),
                          ),
                          StatusChip(e['status']?.toString() ?? 'open'),
                        ]),
                      ))
                  .toList(),
            );
          },
        ),
      ),
    ]);
  }
}

class AdminEscalationDetailScreen extends StatefulWidget {
  final Map<String, dynamic> escalation;
  const AdminEscalationDetailScreen({super.key, required this.escalation});

  @override
  State<AdminEscalationDetailScreen> createState() => _AdminEscalationDetailScreenState();
}

class _AdminEscalationDetailScreenState extends State<AdminEscalationDetailScreen> {
  final _key = GlobalKey<AsyncViewState<List<Map<String, dynamic>>>>();
  final _reply = TextEditingController();
  late String _status = widget.escalation['status']?.toString() ?? 'open';
  int get _id => asInt(widget.escalation['id'])!;

  @override
  void dispose() {
    _reply.dispose();
    super.dispose();
  }

  Future<void> _send() async {
    final text = _reply.text.trim();
    if (text.isEmpty) return;
    final ok = await runAction(context, () => Api().adminReplyEscalation(_id, text), success: 'Reply sent');
    if (ok) {
      _reply.clear();
      _key.currentState?.reload();
    }
  }

  Future<void> _setStatus(String status) async {
    String? note;
    if (status != 'in_progress') {
      note = await promptText(context, title: 'Resolution note', hint: 'How was this handled?');
      if (note == null) return;
    }
    if (!mounted) return;
    final ok = await runAction(context, () => Api().adminUpdateEscalation(_id, status, note: note), success: 'Escalation ${titleCase(status).toLowerCase()}');
    if (ok) setState(() => _status = status);
  }

  @override
  Widget build(BuildContext context) {
    final e = widget.escalation;
    return FeatureScaffold(
      title: 'Escalation #$_id',
      actions: [
        PopupMenuButton<String>(
          onSelected: _setStatus,
          itemBuilder: (_) => const [
            PopupMenuItem(value: 'in_progress', child: Text('Mark in progress')),
            PopupMenuItem(value: 'resolved', child: Text('Resolve')),
            PopupMenuItem(value: 'closed', child: Text('Close')),
          ],
        ),
      ],
      body: Column(children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
          child: FeatureCard(
            child: Row(children: [
              Expanded(child: Text('${e['user_name'] ?? ''} • ${e['user_email'] ?? ''}\n${e['reason'] ?? ''}')),
              StatusChip(_status),
            ]),
          ),
        ),
        Expanded(
          child: AsyncView<List<Map<String, dynamic>>>(
            key: _key,
            loader: () => Api().adminEscalationMessages(_id),
            builder: (context, messages, reload) => ListView(
              padding: const EdgeInsets.symmetric(horizontal: 16),
              children: messages.map((m) {
                final role = m['role']?.toString() ?? 'user';
                final mine = role != 'user';
                return Align(
                  alignment: mine ? Alignment.centerRight : Alignment.centerLeft,
                  child: Container(
                    constraints: const BoxConstraints(maxWidth: 520),
                    margin: const EdgeInsets.only(bottom: 8),
                    padding: const EdgeInsets.all(12),
                    decoration: BoxDecoration(
                      color: mine ? FX.accent.withValues(alpha: 0.12) : FX.card,
                      borderRadius: BorderRadius.circular(14),
                      border: Border.all(color: FX.border),
                    ),
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Text(titleCase(role), style: GoogleFonts.dmSans(fontSize: 11, fontWeight: FontWeight.w700, color: FX.muted)),
                      Text(m['content']?.toString() ?? ''),
                    ]),
                  ),
                );
              }).toList(),
            ),
          ),
        ),
        SafeArea(
          child: Padding(
            padding: const EdgeInsets.all(12),
            child: Row(children: [
              Expanded(child: TextField(controller: _reply, decoration: const InputDecoration(hintText: 'Reply as StayBuddy support'))),
              const SizedBox(width: 8),
              IconButton.filled(style: IconButton.styleFrom(backgroundColor: FX.button), onPressed: _send, icon: const Icon(Icons.send_rounded)),
            ]),
          ),
        ),
      ]),
    );
  }
}

/// Reported conversation messages and chatbot answer reports.
class AdminReportsView extends StatefulWidget {
  const AdminReportsView({super.key});

  @override
  State<AdminReportsView> createState() => _AdminReportsViewState();
}

class _AdminReportsViewState extends State<AdminReportsView> {
  final _key = GlobalKey<AsyncViewState<(List<Map<String, dynamic>>, List<Map<String, dynamic>>)>>();

  Future<(List<Map<String, dynamic>>, List<Map<String, dynamic>>)> _load() async {
    final results = await Future.wait([Api().adminMessageReports(), Api().adminChatbotReports()]);
    return (results[0], results[1]);
  }

  Future<void> _reviewMessage(Map<String, dynamic> r, String status) async {
    final note = await promptText(context, title: status == 'reviewed' ? 'Action taken' : 'Dismiss report', hint: 'Review note');
    if (note == null || !mounted) return;
    final ok = await runAction(context, () => Api().adminReviewMessageReport(asInt(r['id'])!, status, note), success: 'Report updated');
    if (ok) _key.currentState?.reload();
  }

  Future<void> _resolveBot(Map<String, dynamic> r) async {
    final note = await promptText(context, title: 'Resolve chatbot report', hint: 'Resolution note');
    if (note == null || !mounted) return;
    final ok = await runAction(context, () => Api().adminResolveChatbotReport(asInt(r['id'])!, note), success: 'Report resolved');
    if (ok) _key.currentState?.reload();
  }

  @override
  Widget build(BuildContext context) {
    return AsyncView<(List<Map<String, dynamic>>, List<Map<String, dynamic>>)>(
      key: _key,
      loader: _load,
      builder: (context, data, reload) {
        final (messages, bot) = data;
        return ListView(
          padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
          children: [
            SectionTitle('Reported messages (${messages.length})'),
            if (messages.isEmpty) const FeatureCard(child: Text('No reported messages.')),
            ...messages.map((r) => FeatureCard(
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    Row(children: [
                      Expanded(child: Text('Reason: ${titleCase(r['reason'])}', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700))),
                      StatusChip(r['status']?.toString() ?? 'open'),
                    ]),
                    const SizedBox(height: 6),
                    Container(
                      width: double.infinity,
                      padding: const EdgeInsets.all(10),
                      decoration: BoxDecoration(color: FX.surface, borderRadius: BorderRadius.circular(10)),
                      child: Text('"${r['body'] ?? ''}"'),
                    ),
                    if ((r['details'] ?? '').toString().isNotEmpty) Text('Details: ${r['details']}'),
                    Text(fmtDate(r['created_at'], time: true), style: GoogleFonts.dmSans(fontSize: 11.5, color: FX.muted)),
                    if (r['status'] == 'open')
                      Row(children: [
                        TextButton(onPressed: () => _reviewMessage(r, 'reviewed'), child: const Text('Mark reviewed')),
                        TextButton(onPressed: () => _reviewMessage(r, 'dismissed'), child: const Text('Dismiss')),
                      ]),
                  ]),
                )),
            SectionTitle('Chatbot answer reports (${bot.length})'),
            if (bot.isEmpty) const FeatureCard(child: Text('No chatbot reports.')),
            ...bot.map((r) => FeatureCard(
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    Row(children: [
                      Expanded(child: Text(titleCase(r['category'] ?? r['reason'] ?? 'Report'), style: GoogleFonts.dmSans(fontWeight: FontWeight.w700))),
                      StatusChip(r['status']?.toString() ?? 'open'),
                    ]),
                    Text(r['details']?.toString() ?? r['description']?.toString() ?? ''),
                    if (r['status'] != 'resolved') TextButton(onPressed: () => _resolveBot(r), child: const Text('Resolve')),
                  ]),
                )),
          ],
        );
      },
    );
  }
}
