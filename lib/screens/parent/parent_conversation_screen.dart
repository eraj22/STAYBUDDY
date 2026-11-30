import 'dart:async';

import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:video_player/video_player.dart';

import '../../api.dart';
import '../../widgets/chat_composer.dart';

class ParentConversationScreen extends StatefulWidget {
  const ParentConversationScreen({super.key, required this.withWarden});

  final bool withWarden;

  @override
  State<ParentConversationScreen> createState() => _ParentConversationScreenState();
}

class _ParentConversationScreenState extends State<ParentConversationScreen> {
  static const _background = Color(0xFF063E40);
  static const _darkTeal = Color(0xFF074F51);
  static const _teal = Color(0xFF0A6B6E);
  static const _mint = Color(0xFF5DCAA5);

  final _messageController = TextEditingController();
  final _scrollController = ScrollController();
  late final VideoPlayerController _videoController;
  Timer? _refreshTimer;
  List<Map<String, dynamic>> _messages = const [];
  Map<String, dynamic> _child = const {};
  int? _conversationId;
  bool _loading = true;
  bool _sending = false;
  String? _error;
  late bool _withWarden;

  String get _title => _withWarden ? 'Chat with Warden' : 'Chat with Child';
  String get _partnerLabel => _withWarden ? 'Hostel Warden' : (_child['name']?.toString() ?? 'Your child');
  IconData get _partnerIcon => _withWarden ? Icons.support_agent_rounded : Icons.person_rounded;

  @override
  void initState() {
    super.initState();
    _withWarden = widget.withWarden;
    _videoController = VideoPlayerController.asset('assets/images/background.mp4')
      ..initialize().then((_) {
        if (!mounted) return;
        _videoController..setLooping(true)..setVolume(0)..play();
        setState(() {});
      });
    _loadConversation(scrollToEnd: true);
    _refreshTimer = Timer.periodic(const Duration(seconds: 8), (_) => _loadConversation());
  }

  @override
  void dispose() {
    _refreshTimer?.cancel();
    _videoController.dispose();
    _messageController.dispose();
    _scrollController.dispose();
    super.dispose();
  }

  Future<void> _loadConversation({bool scrollToEnd = false}) async {
    try {
      final children = await Api().getParentChildren();
      if (children.isEmpty || children.first is! Map) {
        if (mounted) setState(() { _loading = false; _error = 'No linked child was found.'; });
        return;
      }
      final child = Map<String, dynamic>.from(children.first as Map);
      final studentId = int.tryParse('${child['id'] ?? ''}');
      if (studentId == null) throw Exception('Linked child is unavailable.');
      final opened = await Api().openParentConversation(
        studentId: studentId,
        type: _withWarden ? 'warden_parent' : 'parent_student',
      );
      final conversation = Map<String, dynamic>.from(opened['conversation'] as Map? ?? const {});
      final id = int.tryParse('${conversation['id'] ?? ''}');
      if (id == null) throw Exception('Conversation could not be opened.');
      final rows = await Api().getConversationMessages(id);
      final messages = rows.whereType<Map>().map((row) => Map<String, dynamic>.from(row)).toList();
      if (!mounted) return;
      setState(() {
        _child = child;
        _conversationId = id;
        _messages = messages;
        _loading = false;
        _error = null;
      });
      for (final message in messages) {
        if (message['is_mine'] != true && message['read_at'] == null) {
          final messageId = int.tryParse('${message['id'] ?? ''}');
          if (messageId != null) Api().markConversationMessageRead(messageId).catchError((_) {});
        }
      }
      if (scrollToEnd) _scrollToEnd();
    } catch (error) {
      if (mounted) setState(() { _loading = false; _error = error.toString().replaceFirst('Exception: ', ''); });
    }
  }

  Future<void> _send() async {
    final body = _messageController.text.trim();
    if (body.isEmpty || _conversationId == null || _sending) return;
    setState(() => _sending = true);
    try {
      await Api().sendConversationMessage(conversationId: _conversationId!, body: body);
      _messageController.clear();
      await _loadConversation(scrollToEnd: true);
    } catch (error) {
      if (mounted) _toast(error.toString().replaceFirst('Exception: ', ''), error: true);
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  Future<void> _sendVoice(String audioData, String mimeType) async {
    if (_conversationId == null || _sending) return;
    setState(() => _sending = true);
    try {
      await Api().sendConversationMessage(
        conversationId: _conversationId!,
        body: 'Voice message',
        audioData: audioData,
        audioMime: mimeType,
      );
      await _loadConversation(scrollToEnd: true);
    } catch (error) {
      if (mounted) _toast(error.toString().replaceFirst('Exception: ', ''), error: true);
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  Future<void> _sendAttachments(List<ChatUploadFile> files, String caption) async {
    if (_conversationId == null || _sending || files.isEmpty) return;
    setState(() => _sending = true);
    try {
      final body = caption.trim().isNotEmpty
          ? caption.trim()
          : 'Shared ${files.length} attachment${files.length == 1 ? '' : 's'}';
      final response = await Api().sendConversationMessage(
        conversationId: _conversationId!,
        body: body,
      );
      final message = Map<String, dynamic>.from(response['message'] as Map);
      final messageId = int.tryParse('${message['id'] ?? ''}');
      if (messageId == null) throw Exception('The message was sent, but its attachments could not be linked.');
      for (final file in files) {
        await Api().uploadConversationMessageAttachment(
          messageId: messageId,
          fileName: file.name,
          contentType: file.mimeType,
          bytes: file.bytes,
        );
      }
      await _loadConversation(scrollToEnd: true);
    } catch (error) {
      if (mounted) _toast(error.toString().replaceFirst('Exception: ', ''), error: true);
      rethrow;
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  Future<void> _deleteMessage(Map<String, dynamic> message, String scope) async {
    final id = int.tryParse('${message['id'] ?? ''}');
    if (id == null) return;
    Navigator.pop(context);
    try {
      await Api().deleteConversationMessage(id, scope: scope);
      await _loadConversation();
      if (mounted) _toast(scope == 'everyone' ? 'Message deleted for everyone.' : 'Message deleted for you.');
    } catch (error) {
      if (mounted) _toast(error.toString().replaceFirst('Exception: ', ''), error: true);
    }
  }

  void _showMessageActions(Map<String, dynamic> message) {
    final mine = message['is_mine'] == true;
    showModalBottomSheet<void>(
      context: context,
      backgroundColor: _darkTeal,
      shape: const RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(24))),
      builder: (_) => SafeArea(child: Padding(
        padding: const EdgeInsets.fromLTRB(20, 14, 20, 18),
        child: Column(mainAxisSize: MainAxisSize.min, children: [
          Container(width: 38, height: 4, decoration: BoxDecoration(color: Colors.white24, borderRadius: BorderRadius.circular(8))),
          const SizedBox(height: 12),
          ListTile(leading: const Icon(Icons.delete_outline_rounded, color: Colors.white), title: Text('Delete for me', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w700)), onTap: () => _deleteMessage(message, 'me')),
          if (mine) ListTile(leading: const Icon(Icons.delete_forever_outlined, color: Color(0xFFFF8B8B)), title: Text('Delete for everyone', style: GoogleFonts.dmSans(color: const Color(0xFFFFB0B0), fontWeight: FontWeight.w700)), onTap: () => _deleteMessage(message, 'everyone')),
        ]),
      )),
    );
  }

  void _scrollToEnd() => WidgetsBinding.instance.addPostFrameCallback((_) {
    if (_scrollController.hasClients) _scrollController.animateTo(_scrollController.position.maxScrollExtent, duration: const Duration(milliseconds: 240), curve: Curves.easeOut);
  });

  void _toast(String text, {bool error = false}) => ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(text), backgroundColor: error ? Colors.red.shade700 : _darkTeal, behavior: SnackBarBehavior.floating));

  DateTime? _time(Map<String, dynamic> message) => DateTime.tryParse('${message['created_at'] ?? ''}')?.toLocal();
  String _clock(Map<String, dynamic> message) { final value = _time(message); if (value == null) return ''; final hour = value.hour % 12 == 0 ? 12 : value.hour % 12; return '$hour:${value.minute.toString().padLeft(2, '0')} ${value.hour >= 12 ? 'PM' : 'AM'}'; }
  String _dayLabel(DateTime value) { final today = DateTime.now(); final date = DateTime(value.year, value.month, value.day); final now = DateTime(today.year, today.month, today.day); if (date == now) return 'Today'; if (date == now.subtract(const Duration(days: 1))) return 'Yesterday'; const months = ['January','February','March','April','May','June','July','August','September','October','November','December']; return '${value.day} ${months[value.month - 1]} ${value.year}'; }
  bool _newDay(int index) { if (index == 0) return true; final current = _time(_messages[index]); final previous = _time(_messages[index - 1]); return current == null || previous == null || current.year != previous.year || current.month != previous.month || current.day != previous.day; }

  @override
  Widget build(BuildContext context) => Scaffold(
    resizeToAvoidBottomInset: true,
    backgroundColor: _background,
    body: Stack(children: [
      if (_videoController.value.isInitialized) Positioned.fill(child: FittedBox(fit: BoxFit.cover, child: SizedBox(width: _videoController.value.size.width, height: _videoController.value.size.height, child: VideoPlayer(_videoController)))) else const Positioned.fill(child: ColoredBox(color: _background)),
      Positioned.fill(child: ColoredBox(color: Colors.black.withOpacity(.46))),
      SafeArea(
        child: LayoutBuilder(builder: (context, constraints) {
          final wide = constraints.maxWidth >= 900;
          if (!wide) {
            return Column(children: [_topBar(), _partnerCard(), Expanded(child: _messageList()), _input()]);
          }
          return Row(children: [
            SizedBox(width: 292, child: _contactRail()),
            VerticalDivider(width: 1, thickness: 1, color: _mint.withOpacity(.12)),
            Expanded(child: Column(children: [_topBar(), _partnerCard(), Expanded(child: _messageList()), _input()])),
          ]);
        }),
      ),
    ]),
  );

  Widget _contactRail() => Container(
    color: Colors.black.withOpacity(.22),
    child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Padding(padding: const EdgeInsets.fromLTRB(20, 24, 18, 4), child: Text('Messages', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 20, fontWeight: FontWeight.w800))),
      Padding(padding: const EdgeInsets.fromLTRB(20, 0, 18, 18), child: Text('Your family and hostel contacts', style: GoogleFonts.dmSans(color: Colors.white54, fontSize: 11))),
      _contactTile(
        title: _child['name']?.toString() ?? 'Your child',
        subtitle: _child['hostel_name']?.toString() ?? 'Your child · Student',
        icon: Icons.family_restroom_rounded,
        selected: !_withWarden,
        onTap: () => _switchConversation(false),
      ),
      _contactTile(
        title: 'Hostel warden',
        subtitle: 'Private hostel conversation',
        icon: Icons.support_agent_rounded,
        selected: _withWarden,
        onTap: () => _switchConversation(true),
      ),
      const Spacer(),
      Padding(padding: const EdgeInsets.all(18), child: Text('Messages stay between you and the selected contact.', style: GoogleFonts.dmSans(color: Colors.white38, fontSize: 10, height: 1.5))),
    ]),
  );

  Widget _contactTile({required String title, required String subtitle, required IconData icon, required bool selected, required VoidCallback onTap}) =>
    Padding(padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4), child: Material(
      color: selected ? _teal.withOpacity(.34) : Colors.white.withOpacity(.035),
      borderRadius: BorderRadius.circular(16),
      child: InkWell(onTap: onTap, borderRadius: BorderRadius.circular(16), child: Padding(padding: const EdgeInsets.all(12), child: Row(children: [
        CircleAvatar(radius: 22, backgroundColor: _mint.withOpacity(selected ? .2 : .1), child: Icon(icon, color: _mint, size: 21)),
        const SizedBox(width: 11),
        Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [Text(title, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 12)), const SizedBox(height: 4), Text(subtitle, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: Colors.white54, fontSize: 10))])),
        if (selected) Icon(Icons.circle, color: _mint, size: 8),
      ]))),
    ));

  Future<void> _switchConversation(bool withWarden) async {
    if (_withWarden == withWarden) return;
    setState(() { _withWarden = withWarden; _loading = true; _error = null; });
    await _loadConversation(scrollToEnd: true);
  }

  Widget _topBar() => Padding(padding: const EdgeInsets.fromLTRB(10, 8, 18, 8), child: Row(children: [
    IconButton(onPressed: () => Navigator.pop(context), icon: const Icon(Icons.arrow_back_ios_new_rounded, color: Colors.white, size: 20)),
    const SizedBox(width: 4), Expanded(child: Text(_title, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w700))),
    if (MediaQuery.sizeOf(context).width < 900)
      PopupMenuButton<bool>(
        tooltip: 'Switch conversation',
        color: _darkTeal,
        icon: Icon(Icons.people_alt_outlined, color: _mint),
        onSelected: _switchConversation,
        itemBuilder: (_) => [
          PopupMenuItem(value: false, child: Text(_child['name']?.toString() ?? 'Your child', style: GoogleFonts.dmSans(color: Colors.white))),
          PopupMenuItem(value: true, child: Text('Hostel warden', style: GoogleFonts.dmSans(color: Colors.white))),
        ],
      ),
    Container(width: 42, height: 42, decoration: BoxDecoration(shape: BoxShape.circle, color: Colors.white.withOpacity(.07), border: Border.all(color: _mint.withOpacity(.14))), child: Icon(_partnerIcon, color: _mint, size: 21)),
  ]));

  Widget _partnerCard() => Padding(padding: const EdgeInsets.fromLTRB(18, 2, 18, 5), child: Container(padding: const EdgeInsets.all(12), decoration: BoxDecoration(color: Colors.black.withOpacity(.28), borderRadius: BorderRadius.circular(18), border: Border.all(color: _mint.withOpacity(.11))), child: Row(children: [
    Container(width: 39, height: 39, decoration: BoxDecoration(color: _teal.withOpacity(.2), shape: BoxShape.circle), child: Icon(_partnerIcon, color: _mint, size: 22)),
    const SizedBox(width: 10), Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [Text(_partnerLabel, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w800)), const SizedBox(height: 2), Text(_withWarden ? 'Private hostel conversation' : 'Private family conversation', style: GoogleFonts.dmSans(color: Colors.white54, fontSize: 10))])),
  ])));

  Widget _messageList() {
    if (_loading) return const Center(child: CircularProgressIndicator(color: _mint));
    if (_error != null) return Center(child: Padding(padding: const EdgeInsets.all(28), child: Text(_error!, textAlign: TextAlign.center, style: GoogleFonts.dmSans(color: Colors.white70))));
    if (_messages.isEmpty) return Center(child: Text('No messages yet. Start the conversation.', style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 12)));
    return ListView.builder(controller: _scrollController, physics: const BouncingScrollPhysics(), padding: const EdgeInsets.fromLTRB(18, 8, 18, 14), itemCount: _messages.length, itemBuilder: (_, index) => Column(children: [if (_newDay(index)) _dateSeparator(_time(_messages[index])), _bubble(_messages[index])]));
  }

  Widget _dateSeparator(DateTime? date) => Padding(padding: const EdgeInsets.symmetric(vertical: 10), child: Container(padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 5), decoration: BoxDecoration(color: Colors.black.withOpacity(.28), borderRadius: BorderRadius.circular(12)), child: Text(date == null ? 'Messages' : _dayLabel(date), style: GoogleFonts.dmSans(color: Colors.white60, fontSize: 10, fontWeight: FontWeight.w700))));

  Widget _bubble(Map<String, dynamic> message) {
    final mine = message['is_mine'] == true;
    final deleted = message['deleted_for_everyone'] == true;
    final body = message['body']?.toString() ?? '';
    return Align(alignment: mine ? Alignment.centerRight : Alignment.centerLeft, child: GestureDetector(onLongPress: deleted ? null : () => _showMessageActions(message), child: Container(constraints: BoxConstraints(maxWidth: MediaQuery.of(context).size.width * .76), margin: const EdgeInsets.only(bottom: 9), padding: const EdgeInsets.fromLTRB(13, 10, 13, 8), decoration: BoxDecoration(color: mine ? _teal.withOpacity(.78) : _darkTeal.withOpacity(.86), borderRadius: BorderRadius.only(topLeft: const Radius.circular(17), topRight: const Radius.circular(17), bottomLeft: Radius.circular(mine ? 17 : 5), bottomRight: Radius.circular(mine ? 5 : 17)), border: Border.all(color: mine ? _mint.withOpacity(.14) : Colors.white.withOpacity(.07))), child: Column(crossAxisAlignment: CrossAxisAlignment.end, children: [
      if (!deleted && message['audio_data'] != null)
        VoiceMessageBubble(audioData: '${message['audio_data']}', mimeType: '${message['audio_mime'] ?? 'audio/webm'}'),
      if (deleted || message['audio_data'] == null || body != 'Voice message')
        Align(alignment: Alignment.centerLeft, child: Text(deleted ? 'This message was deleted' : body, style: GoogleFonts.dmSans(color: deleted ? Colors.white54 : Colors.white, fontSize: 12, height: 1.42, fontStyle: deleted ? FontStyle.italic : FontStyle.normal))),
      if (!deleted)
        for (final raw in (message['attachments'] as List? ?? const []))
          if (raw is Map) ChatAttachmentView(attachment: Map<String, dynamic>.from(raw), hostelChat: false, darkSurface: true),
      const SizedBox(height: 5), Row(mainAxisSize: MainAxisSize.min, children: [Text(_clock(message), style: GoogleFonts.dmSans(color: Colors.white38, fontSize: 9)), if (mine) ...[const SizedBox(width: 4), Icon(message['read_at'] == null ? Icons.done_rounded : Icons.done_all_rounded, color: _mint, size: 14)]]),
    ]))));
  }

  Widget _input() => SafeArea(
        top: false,
        child: ChatComposer(
          sending: _sending,
          onSendText: (text) async {
            _messageController.text = text;
            await _send();
          },
          onSendVoice: _sendVoice,
          onSendAttachments: _sendAttachments,
        ),
      );
}
