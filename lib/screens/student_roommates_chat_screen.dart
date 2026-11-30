import 'dart:async';

import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../theme.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';

class StudentRoommatesChatScreen extends StatefulWidget {
  const StudentRoommatesChatScreen({
    super.key,
    required this.hostelId,
    required this.hostelName,
  });

  final int hostelId;
  final String hostelName;

  @override
  State<StudentRoommatesChatScreen> createState() =>
      _StudentRoommatesChatScreenState();
}

class _StudentRoommatesChatScreenState
    extends State<StudentRoommatesChatScreen> {
  final _message = TextEditingController();
  final _scroll = ScrollController();
  List<Map<String, dynamic>> _messages = const [];
  int? _userId;
  bool _loading = true;
  bool _sending = false;
  String? _error;
  Timer? _poller;

  @override
  void initState() {
    super.initState();
    _load();
    _poller = Timer.periodic(const Duration(seconds: 5), (_) => _load(silent: true));
  }

  @override
  void dispose() {
    _poller?.cancel();
    _message.dispose();
    _scroll.dispose();
    super.dispose();
  }

  Future<void> _load({bool silent = false}) async {
    try {
      final values = await Future.wait([
        Api().getHostelChat(hostelId: widget.hostelId, channel: 'roommates'),
        AuthStore.getUser(),
      ]);
      final data = Map<String, dynamic>.from(values[0] as Map);
      final messages = List<dynamic>.from(data['messages'] as List? ?? const [])
          .whereType<Map>()
          .map((item) => Map<String, dynamic>.from(item))
          .toList();
      if (mounted) {
        setState(() {
          _messages = messages;
          _userId = int.tryParse('${(values[1] as Map?)?['id']}');
          _loading = false;
          _error = null;
        });
        if (!silent) _scrollToBottom();
      }
    } catch (error) {
      if (mounted) {
        setState(() {
          _loading = false;
          _error = error.toString().replaceFirst('Exception: ', '');
        });
      }
    }
  }

  Future<void> _send() async {
    final text = _message.text.trim();
    if (text.isEmpty || _sending) return;
    setState(() => _sending = true);
    _message.clear();
    try {
      await Api().sendHostelChat(
        hostelId: widget.hostelId,
        channel: 'roommates',
        body: text,
      );
      await _load();
    } catch (error) {
      if (mounted) {
        _message.text = text;
        setState(() => _error = error.toString().replaceFirst('Exception: ', ''));
      }
    } finally {
      if (mounted) setState(() => _sending = false);
    }
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) {
        _scroll.animateTo(
          _scroll.position.maxScrollExtent,
          duration: const Duration(milliseconds: 220),
          curve: Curves.easeOut,
        );
      }
    });
  }

  @override
  Widget build(BuildContext context) => ResponsiveShell(
        child: Scaffold(
          backgroundColor: Colors.transparent,
          body: VideoBackground(
            assetPath: 'assets/images/background.mp4',
            overlayOpacity: .22,
            tintColor: AppTheme.tealDeep,
            tintOpacity: .12,
            cardMargin: const EdgeInsets.all(12),
            cardRadius: 30,
            cardColor: const Color(0x88003331),
            child: SafeArea(
              child: Column(
                children: [
                  Padding(
                    padding: const EdgeInsets.fromLTRB(12, 7, 16, 10),
                    child: Row(
                      children: [
                        IconButton(
                          onPressed: () => Navigator.pop(context),
                          icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                        ),
                        const SizedBox(width: 5),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text('Chat with Roommates', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w800)),
                              Text(widget.hostelName, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 10.5)),
                            ],
                          ),
                        ),
                        IconButton(
                          tooltip: 'Refresh messages',
                          onPressed: _loading ? null : _load,
                          icon: const Icon(Icons.refresh_rounded, color: AppTheme.tealMint),
                        ),
                      ],
                    ),
                  ),
                  if (_error != null)
                    Padding(
                      padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
                      child: Text(_error!, style: const TextStyle(color: Color(0xFFFFA29B), fontSize: 11)),
                    ),
                  Expanded(
                    child: Center(
                      child: SizedBox(
                        width: double.infinity,
                        child: _loading
                            ? const Center(child: CircularProgressIndicator(color: AppTheme.tealMint))
                            : _messages.isEmpty
                                ? Center(
                                child: Padding(
                                  padding: const EdgeInsets.all(28),
                                  child: Column(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      Icon(Icons.groups_rounded, size: 42, color: AppTheme.tealMint.withOpacity(.8)),
                                      const SizedBox(height: 12),
                                      Text('Start the roommate conversation', textAlign: TextAlign.center, style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 15)),
                                      const SizedBox(height: 6),
                                      Text('Messages are shared with students in your hostel.', textAlign: TextAlign.center, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 12)),
                                    ],
                                  ),
                                ),
                                  )
                                : ListView.builder(
                                    controller: _scroll,
                                    padding: const EdgeInsets.fromLTRB(16, 8, 16, 16),
                                    itemCount: _messages.length,
                                    itemBuilder: (_, index) => Column(children: [
                                      if (_showDay(index)) _dateSeparator(_messageDate(_messages[index])),
                                      _bubble(_messages[index]),
                                    ]),
                                  ),
                      ),
                    ),
                  ),
                  Center(
                    child: SizedBox(
                      width: double.infinity,
                      child: Container(
                        padding: const EdgeInsets.fromLTRB(12, 10, 12, 12),
                        decoration: const BoxDecoration(color: Color(0xB8002423)),
                        child: Row(
                      children: [
                        Expanded(
                          child: TextField(
                            controller: _message,
                            minLines: 1,
                            maxLines: 4,
                            textCapitalization: TextCapitalization.sentences,
                            onSubmitted: (_) => _send(),
                            style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13),
                            decoration: InputDecoration(
                              hintText: 'Write a message…',
                              hintStyle: GoogleFonts.dmSans(color: Colors.white54, fontSize: 12),
                              filled: true,
                              fillColor: const Color(0xB0001717),
                              contentPadding: const EdgeInsets.symmetric(horizontal: 15, vertical: 12),
                              border: OutlineInputBorder(borderRadius: BorderRadius.circular(20), borderSide: BorderSide(color: Colors.white.withOpacity(.1))),
                              enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(20), borderSide: BorderSide(color: Colors.white.withOpacity(.1))),
                              focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(20), borderSide: const BorderSide(color: AppTheme.tealMint)),
                            ),
                          ),
                        ),
                        const SizedBox(width: 9),
                        IconButton.filled(
                          onPressed: _sending ? null : _send,
                          style: IconButton.styleFrom(backgroundColor: AppTheme.teal, foregroundColor: Colors.white, minimumSize: const Size(48, 48)),
                          icon: _sending
                              ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white))
                              : const Icon(Icons.send_rounded),
                        ),
                      ],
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

  Widget _bubble(Map<String, dynamic> message) {
    final mine = int.tryParse('${message['sender_user_id']}') == _userId;
    final name = message['sender_name']?.toString() ?? 'Roommate';
    return Align(
      alignment: mine ? Alignment.centerRight : Alignment.centerLeft,
      child: Container(
        constraints: const BoxConstraints(maxWidth: 310),
        margin: const EdgeInsets.only(bottom: 9),
        padding: const EdgeInsets.fromLTRB(13, 10, 13, 8),
        decoration: BoxDecoration(
          color: mine ? const Color(0xDD08766F) : const Color(0xD9003635),
          borderRadius: BorderRadius.only(
            topLeft: const Radius.circular(17),
            topRight: const Radius.circular(17),
            bottomLeft: Radius.circular(mine ? 17 : 5),
            bottomRight: Radius.circular(mine ? 5 : 17),
          ),
          border: Border.all(color: Colors.white.withOpacity(.08)),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            if (!mine) ...[
              Text(name, style: GoogleFonts.dmSans(color: AppTheme.tealMint, fontSize: 10, fontWeight: FontWeight.w800)),
              const SizedBox(height: 3),
            ],
            Text(message['body']?.toString() ?? '', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 12.5, height: 1.4)),
            const SizedBox(height: 4),
            Align(
              alignment: Alignment.centerRight,
              child: Text(_time(message['created_at']), style: GoogleFonts.dmSans(color: Colors.white54, fontSize: 9)),
            ),
          ],
        ),
      ),
    );
  }

  DateTime? _messageDate(Map<String, dynamic> message) => DateTime.tryParse('${message['created_at'] ?? ''}')?.toLocal();

  bool _showDay(int index) {
    if (index == 0) return true;
    final current = _messageDate(_messages[index]), previous = _messageDate(_messages[index - 1]);
    return current == null || previous == null || current.year != previous.year || current.month != previous.month || current.day != previous.day;
  }

  Widget _dateSeparator(DateTime? date) {
    final now = DateTime.now(), today = DateTime(now.year, now.month, now.day);
    final day = date == null ? null : DateTime(date.year, date.month, date.day);
    final label = day == null ? 'Messages' : day == today ? 'Today' : day == today.subtract(const Duration(days: 1)) ? 'Yesterday' : '${day.day} ${const ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][day.month - 1]} ${day.year}';
    return Padding(padding: const EdgeInsets.symmetric(vertical: 11), child: Center(child: Container(padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 5), decoration: BoxDecoration(color: Colors.black.withOpacity(.28), borderRadius: BorderRadius.circular(12)), child: Text(label, style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 9, fontWeight: FontWeight.w700)))));
  }

  String _time(dynamic raw) {
    final date = DateTime.tryParse(raw?.toString() ?? '')?.toLocal();
    if (date == null) return '';
    final hour = date.hour % 12 == 0 ? 12 : date.hour % 12;
    return '$hour:${date.minute.toString().padLeft(2, '0')} ${date.hour < 12 ? 'AM' : 'PM'}';
  }
}
