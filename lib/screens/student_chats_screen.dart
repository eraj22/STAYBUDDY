import 'dart:async';

import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../theme.dart';
import '../widgets/chat_composer.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';

/// One inbox for the student's parents, hostel warden, and hostel roommates.
class StudentChatsScreen extends StatefulWidget {
  const StudentChatsScreen({super.key, required this.hostelId, required this.hostelName});
  final int hostelId;
  final String hostelName;

  @override
  State<StudentChatsScreen> createState() => _StudentChatsScreenState();
}

class _StudentChatsScreenState extends State<StudentChatsScreen> {
  static const _ink = Color(0xFF073A3A);
  static const _panel = Color(0xFFF8FBFA);
  static const _muted = Color(0xFF708784);

  final _scroll = ScrollController();
  List<Map<String, dynamic>> _contacts = [];
  List<Map<String, dynamic>> _messages = [];
  Map<String, dynamic>? _active;
  int? _conversationId;
  int? _myId;
  bool _loadingContacts = true;
  bool _loadingMessages = false;
  bool _sending = false;
  bool _opening = false;
  String? _error;
  Timer? _poller;
  bool _mobileConversation = false;

  bool get _roommates => _active?['type'] == 'roommates';

  @override
  void initState() {
    super.initState();
    _loadContacts();
    _poller = Timer.periodic(const Duration(seconds: 5), (_) {
      if (_active != null) _loadMessages(silent: true);
    });
  }

  @override
  void dispose() {
    _poller?.cancel();
    _scroll.dispose();
    super.dispose();
  }

  Future<void> _loadContacts() async {
    setState(() { _loadingContacts = true; _error = null; });
    try {
      final results = await Future.wait([
        Api().getStudentChatContacts(widget.hostelId),
        AuthStore.getUser(),
      ]);
      final data = Map<String, dynamic>.from(results[0] as Map);
      final contacts = <Map<String, dynamic>>[
        ...(data['parents'] as List? ?? const []).whereType<Map>().map((row) => {...Map<String, dynamic>.from(row), 'type': 'parent'}),
        ...(data['wardens'] as List? ?? const []).whereType<Map>().map((row) => {...Map<String, dynamic>.from(row), 'type': 'warden'}),
      ];
      contacts.insert(0, {'type': 'roommates', 'name': 'Roommates', 'id': 'group', 'subtitle': 'Everyone in your hostel'});
      if (!mounted) return;
      setState(() {
        _contacts = contacts;
        _myId = int.tryParse('${(results[1] as Map?)?['id']}');
        _loadingContacts = false;
      });
      if (contacts.isNotEmpty && MediaQuery.sizeOf(context).width >= 850) {
        await _select(contacts.first, wide: true);
      }
    } catch (error) {
      if (mounted) setState(() { _loadingContacts = false; _error = _cleanError(error); });
    }
  }

  String _cleanError(Object error) => error.toString().replaceFirst('Exception: ', '');

  Future<void> _select(Map<String, dynamic> contact, {bool? wide}) async {
    setState(() {
      _active = contact;
      _conversationId = null;
      _messages = [];
      _loadingMessages = true;
      _error = null;
      _mobileConversation = true;
      _opening = true;
    });
    try {
      if (contact['type'] == 'roommates') {
        await _loadMessages();
      } else {
        final response = await Api().openStudentConversation(
          hostelId: widget.hostelId,
          recipientType: '${contact['type']}',
          recipientUserId: int.parse('${contact['id']}'),
        );
        final conversation = Map<String, dynamic>.from(response['conversation'] as Map);
        _conversationId = int.parse('${conversation['id']}');
        await _loadMessages();
      }
    } catch (error) {
      if (mounted) setState(() { _loadingMessages = false; _error = _cleanError(error); });
    } finally {
      if (mounted) setState(() => _opening = false);
    }
  }

  Future<void> _loadMessages({bool silent = false}) async {
    final active = _active;
    if (active == null) return;
    try {
      final List<dynamic> rows;
      if (active['type'] == 'roommates') {
        final result = await Api().getHostelChat(hostelId: widget.hostelId, channel: 'roommates');
        rows = List<dynamic>.from(result['messages'] as List? ?? const []);
      } else {
        final id = _conversationId;
        if (id == null) return;
        rows = await Api().getConversationMessages(id);
      }
      if (!mounted || !identical(active, _active)) return;
      setState(() {
        _messages = rows.whereType<Map>().map((row) => Map<String, dynamic>.from(row)).toList();
        _loadingMessages = false;
      });
      if (!silent) _scrollToEnd();
      if (active['type'] != 'roommates') {
        for (final message in _messages) {
          if (message['is_mine'] == true || message['read_at'] != null) continue;
          final id = int.tryParse('${message['id'] ?? ''}');
          if (id != null) Api().markConversationMessageRead(id).catchError((_) {});
        }
      }
    } catch (error) {
      if (mounted) setState(() { _loadingMessages = false; _error = _cleanError(error); });
    }
  }

  void _scrollToEnd() => WidgetsBinding.instance.addPostFrameCallback((_) {
    if (_scroll.hasClients) _scroll.animateTo(_scroll.position.maxScrollExtent, duration: const Duration(milliseconds: 230), curve: Curves.easeOut);
  });

  Future<void> _sendText(String text) async {
    if (text.trim().isEmpty || _sending || _active == null) return;
    await _send(body: text.trim());
  }

  Future<void> _sendVoice(String audio, String mime) => _send(body: 'Voice message', audio: audio, mime: mime);

  Future<void> _sendAttachments(List<ChatUploadFile> files, String caption) async {
    if (_sending || _active == null || files.isEmpty) return;
    setState(() => _sending = true);
    try {
      final body = caption.trim().isNotEmpty
          ? caption.trim()
          : 'Shared ${files.length} attachment${files.length == 1 ? '' : 's'}';
      final response = _roommates
          ? await Api().sendHostelChat(hostelId: widget.hostelId, channel: 'roommates', body: body)
          : await Api().sendConversationMessage(conversationId: _conversationId!, body: body);
      final message = Map<String, dynamic>.from(response['message'] as Map);
      final messageId = int.tryParse('${message['id'] ?? ''}');
      if (messageId == null) throw Exception('The message was sent, but its attachments could not be linked.');
      for (final file in files) {
        if (_roommates) {
          await Api().uploadHostelChatMessageAttachment(messageId: messageId, fileName: file.name, contentType: file.mimeType, bytes: file.bytes);
        } else {
          await Api().uploadConversationMessageAttachment(messageId: messageId, fileName: file.name, contentType: file.mimeType, bytes: file.bytes);
        }
      }
      await _loadMessages();
    } catch (error) {
      if (mounted) setState(() => _error = _cleanError(error));
      rethrow;
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  Future<void> _send({required String body, String? audio, String? mime}) async {
    if (_sending || _active == null) return;
    setState(() => _sending = true);
    try {
      if (_roommates) {
        await Api().sendHostelChat(hostelId: widget.hostelId, channel: 'roommates', body: body, audioData: audio, audioMime: mime);
      } else {
        final id = _conversationId;
        if (id == null) return;
        await Api().sendConversationMessage(conversationId: id, body: body, audioData: audio, audioMime: mime);
      }
      await _loadMessages();
    } catch (error) {
      if (mounted) setState(() => _error = _cleanError(error));
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  @override
  Widget build(BuildContext context) => ResponsiveShell(
    child: Scaffold(
      backgroundColor: Colors.transparent,
      body: VideoBackground(
        assetPath: 'assets/images/background.mp4',
        overlayOpacity: .24,
        tintColor: AppTheme.tealDeep,
        tintOpacity: .16,
        cardMargin: const EdgeInsets.all(12),
        cardRadius: 28,
        cardColor: const Color(0xC9073534),
        child: SafeArea(child: Column(children: [
          _topBar(),
          Expanded(child: LayoutBuilder(builder: (context, box) {
            final wide = box.maxWidth >= 850;
            if (!wide && _mobileConversation) return _conversation(showBack: true);
            return Row(children: [
              SizedBox(width: wide ? 320 : box.maxWidth, child: _contactList()),
              if (wide) ...[
                Container(width: 1, color: Colors.white.withOpacity(.12)),
                Expanded(child: _active == null ? _welcome() : _conversation()),
              ],
            ]);
          })),
        ])),
      ),
    ),
  );

  Widget _topBar() => Padding(
    padding: const EdgeInsets.fromLTRB(16, 8, 18, 12),
    child: Row(children: [
      IconButton(onPressed: () => Navigator.pop(context), icon: const Icon(Icons.arrow_back_rounded, color: Colors.white), style: IconButton.styleFrom(backgroundColor: Colors.white.withOpacity(.09))),
      const SizedBox(width: 10),
      Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Text('Messages', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 19)),
        Text(widget.hostelName, style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 11)),
      ])),
      IconButton(onPressed: _loadingContacts ? null : _loadContacts, tooltip: 'Refresh contacts', icon: const Icon(Icons.refresh_rounded, color: AppTheme.tealMint)),
    ]),
  );

  Widget _contactList() => Container(
    margin: const EdgeInsets.fromLTRB(10, 0, 8, 10),
    decoration: BoxDecoration(color: _panel, borderRadius: BorderRadius.circular(22)),
    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      Padding(padding: const EdgeInsets.fromLTRB(18, 18, 18, 4), child: Text('Your contacts', style: GoogleFonts.dmSans(color: _ink, fontWeight: FontWeight.w800, fontSize: 17))),
      Padding(padding: const EdgeInsets.fromLTRB(18, 0, 18, 13), child: Text('Parents, hostel staff and roommates', style: GoogleFonts.dmSans(color: _muted, fontSize: 11))),
      if (_loadingContacts) const Expanded(child: Center(child: CircularProgressIndicator(color: AppTheme.tealMint)))
      else if (_error != null && _contacts.isEmpty) Expanded(child: Center(child: Padding(padding: const EdgeInsets.all(18), child: Text(_error!, textAlign: TextAlign.center, style: GoogleFonts.dmSans(color: _muted)))))
      else Expanded(child: ListView(padding: const EdgeInsets.fromLTRB(9, 0, 9, 10), children: [
        _section('HOSTEL'),
        ..._contacts.where((c) => c['type'] == 'roommates').map(_contactTile),
        _section('PEOPLE'),
        ..._contacts.where((c) => c['type'] != 'roommates').map(_contactTile),
      ])),
      Padding(padding: const EdgeInsets.fromLTRB(16, 6, 16, 15), child: Row(children: [const Icon(Icons.lock_outline_rounded, size: 14, color: _muted), const SizedBox(width: 7), Expanded(child: Text('Private conversations with your verified hostel contacts', style: GoogleFonts.dmSans(color: _muted, fontSize: 10)))])),
    ]),
  );

  Widget _section(String label) => Padding(padding: const EdgeInsets.fromLTRB(11, 12, 11, 6), child: Text(label, style: GoogleFonts.dmSans(color: _muted, fontSize: 9, fontWeight: FontWeight.w800, letterSpacing: 1)));

  Widget _contactTile(Map<String, dynamic> contact) {
    final selected = identical(contact, _active);
    final type = '${contact['type']}';
    final icon = type == 'roommates' ? Icons.groups_rounded : type == 'warden' ? Icons.support_agent_rounded : Icons.family_restroom_rounded;
    final subtitle = type == 'roommates' ? 'Shared hostel chat' : type == 'parent' ? (contact['relationship']?.toString() ?? 'Parent / guardian') : (contact['shift']?.toString().trim().isNotEmpty == true ? 'Warden · ${contact['shift']}' : 'Hostel warden');
    return Padding(padding: const EdgeInsets.only(bottom: 4), child: Material(
      color: selected ? const Color(0xFFE2F4EF) : Colors.transparent,
      borderRadius: BorderRadius.circular(15),
      child: InkWell(onTap: _opening ? null : () => _select(contact), borderRadius: BorderRadius.circular(15), child: Padding(padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 10), child: Row(children: [
        CircleAvatar(radius: 22, backgroundColor: selected ? const Color(0xFFC8EBE0) : const Color(0xFFEDF4F2), child: Icon(icon, color: const Color(0xFF138677), size: 20)),
        const SizedBox(width: 11),
        Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [Text('${contact['name'] ?? (type == 'roommates' ? 'Roommates' : 'Contact')}', maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: _ink, fontWeight: FontWeight.w800, fontSize: 12)), const SizedBox(height: 3), Text(subtitle, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: _muted, fontSize: 10))])),
        if (selected) const Icon(Icons.circle, size: 8, color: Color(0xFF18A486)),
      ]))),
    ));
  }

  Widget _welcome() => Center(child: Column(mainAxisSize: MainAxisSize.min, children: [
    Container(width: 72, height: 72, decoration: const BoxDecoration(color: Color(0x224BD0AE), shape: BoxShape.circle), child: const Icon(Icons.forum_rounded, color: AppTheme.tealMint, size: 32)),
    const SizedBox(height: 16),
    Text('A little closer, wherever you are.', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 17, fontWeight: FontWeight.w800)),
    const SizedBox(height: 6),
    Text('Choose someone from your contacts to start chatting.', style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 12)),
  ]));

  Widget _conversation({bool showBack = false}) {
    final active = _active;
    if (active == null) return _welcome();
    final type = '${active['type']}';
    final icon = type == 'roommates' ? Icons.groups_rounded : type == 'warden' ? Icons.support_agent_rounded : Icons.person_rounded;
    return Container(
      margin: const EdgeInsets.fromLTRB(4, 0, 10, 10),
      decoration: BoxDecoration(color: _panel.withOpacity(.98), borderRadius: BorderRadius.circular(22)),
      clipBehavior: Clip.antiAlias,
      child: Column(children: [
        Padding(padding: const EdgeInsets.fromLTRB(13, 11, 14, 11), child: Row(children: [
          if (showBack) IconButton(onPressed: () => setState(() => _mobileConversation = false), icon: const Icon(Icons.arrow_back_rounded, color: _ink)),
          CircleAvatar(backgroundColor: const Color(0xFFE2F4EF), child: Icon(icon, color: const Color(0xFF138677), size: 20)),
          const SizedBox(width: 10),
          Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [Text('${active['name'] ?? 'Roommates'}', style: GoogleFonts.dmSans(color: _ink, fontWeight: FontWeight.w800, fontSize: 13)), Text(type == 'roommates' ? 'Messages shared with hostel residents' : type == 'warden' ? 'Private chat · Hostel warden' : 'Private chat · ${active['relationship'] ?? 'Parent / guardian'}', style: GoogleFonts.dmSans(color: _muted, fontSize: 10))])),
          IconButton(onPressed: _loadingMessages ? null : () => _loadMessages(), tooltip: 'Refresh messages', icon: const Icon(Icons.refresh_rounded, color: Color(0xFF138677))),
        ])),
        Divider(height: 1, color: _ink.withOpacity(.08)),
        if (_error != null) Padding(padding: const EdgeInsets.all(8), child: Text(_error!, style: GoogleFonts.dmSans(color: Colors.red.shade700, fontSize: 11))),
        Expanded(child: _opening || _loadingMessages
          ? const Center(child: CircularProgressIndicator(color: AppTheme.tealMint))
          : _messages.isEmpty ? Center(child: Column(mainAxisSize: MainAxisSize.min, children: [Icon(icon, color: const Color(0xFF61BFA5), size: 34), const SizedBox(height: 12), Text('Start the conversation', style: GoogleFonts.dmSans(color: _ink, fontSize: 15, fontWeight: FontWeight.w800)), const SizedBox(height: 5), Text(type == 'roommates' ? 'Share a note with your hostelmates.' : 'Send the first message.', style: GoogleFonts.dmSans(color: _muted, fontSize: 11))]))
          : ListView.builder(controller: _scroll, padding: const EdgeInsets.fromLTRB(18, 15, 18, 12), itemCount: _messages.length, itemBuilder: (_, index) => Column(children: [if (_showDay(index)) _dateSeparator(_messageDate(_messages[index])), _bubble(_messages[index])]))),
        ChatComposer(onSendText: _sendText, onSendVoice: _sendVoice, onSendAttachments: _sendAttachments, sending: _sending, hint: 'Write a message…', lightSurface: true),
      ]),
    );
  }

  Widget _bubble(Map<String, dynamic> message) {
    final mine = message['is_mine'] == true || int.tryParse('${message['sender_user_id'] ?? ''}') == _myId;
    final audio = message['audio_data']?.toString();
    final stamp = DateTime.tryParse('${message['created_at'] ?? ''}')?.toLocal();
    final time = stamp == null ? '' : '${stamp.hour % 12 == 0 ? 12 : stamp.hour % 12}:${stamp.minute.toString().padLeft(2, '0')} ${stamp.hour >= 12 ? 'PM' : 'AM'}';
    return Align(alignment: mine ? Alignment.centerRight : Alignment.centerLeft, child: Container(
      constraints: const BoxConstraints(maxWidth: 420),
      margin: const EdgeInsets.only(bottom: 9),
      padding: const EdgeInsets.fromLTRB(13, 10, 13, 7),
      decoration: BoxDecoration(color: mine ? const Color(0xFF148A7C) : Colors.white, borderRadius: BorderRadius.only(topLeft: const Radius.circular(18), topRight: const Radius.circular(18), bottomLeft: Radius.circular(mine ? 18 : 5), bottomRight: Radius.circular(mine ? 5 : 18)), boxShadow: [BoxShadow(color: _ink.withOpacity(.06), blurRadius: 10, offset: const Offset(0, 3))]),
      child: Column(crossAxisAlignment: CrossAxisAlignment.end, children: [
        if (!mine && typeIsRoommateMessage(message)) Padding(padding: const EdgeInsets.only(bottom: 4), child: Text('${message['sender_name'] ?? 'Hostel resident'}', style: GoogleFonts.dmSans(color: const Color(0xFF138677), fontWeight: FontWeight.w800, fontSize: 9))),
        if (audio != null) VoiceMessageBubble(audioData: audio, mimeType: '${message['audio_mime'] ?? 'audio/webm'}', darkSurface: !mine),
        if (audio == null || '${message['body'] ?? ''}' != 'Voice message')
          Align(alignment: Alignment.centerLeft, child: Text('${message['body'] ?? ''}', style: GoogleFonts.dmSans(color: mine ? Colors.white : _ink, fontSize: 12, height: 1.4))),
        for (final raw in (message['attachments'] as List? ?? const []))
          if (raw is Map) ChatAttachmentView(key: ValueKey('hostel-${raw['id']}'), attachment: Map<String, dynamic>.from(raw), hostelChat: _roommates, darkSurface: mine),
        const SizedBox(height: 4), Text(time, style: GoogleFonts.dmSans(color: mine ? Colors.white70 : _muted, fontSize: 9)),
      ]),
    ));
  }

  DateTime? _messageDate(Map<String, dynamic> message) => DateTime.tryParse('${message['created_at'] ?? ''}')?.toLocal();

  bool _showDay(int index) {
    if (index == 0) return true;
    final current = _messageDate(_messages[index]);
    final previous = _messageDate(_messages[index - 1]);
    return current == null || previous == null || current.year != previous.year || current.month != previous.month || current.day != previous.day;
  }

  Widget _dateSeparator(DateTime? date) {
    final now = DateTime.now();
    final today = DateTime(now.year, now.month, now.day);
    final day = date == null ? null : DateTime(date.year, date.month, date.day);
    final label = day == null ? 'Messages' : day == today ? 'Today' : day == today.subtract(const Duration(days: 1)) ? 'Yesterday' : '${day.day} ${_month(day.month)} ${day.year}';
    return Padding(padding: const EdgeInsets.symmetric(vertical: 12), child: Row(children: [Expanded(child: Divider(color: _ink.withOpacity(.12))), Padding(padding: const EdgeInsets.symmetric(horizontal: 10), child: Text(label, style: GoogleFonts.dmSans(color: _muted, fontSize: 10, fontWeight: FontWeight.w700))), Expanded(child: Divider(color: _ink.withOpacity(.12)))]));
  }

  String _month(int month) => const ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][month - 1];

  bool typeIsRoommateMessage(Map<String, dynamic> _) => _roommates;
}
