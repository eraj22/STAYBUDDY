import 'dart:math';

import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:http/http.dart' as http;
import 'package:url_launcher/url_launcher.dart';

import '../api.dart';
import '../theme.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';
import '../widgets/feature_ui.dart' show asInt;
import '../widgets/voice_input_sheet.dart';
import '../widgets/chat_reply_text.dart';
import 'hostel_detail_screen.dart';
import 'my_bookings_screen.dart';
import 'owner/complaints/owner_complaints_screen.dart';
import 'owner/credentials/owner_credentials_screen.dart';
import 'owner/fees/owner_fees_screen.dart';
import 'owner/rooms/owner_rooms_screen.dart';
import 'owner/students/owner_students_screen.dart';
import 'owner/wardens/add_warden_screen.dart';
import 'owner/wardens/owner_wardens_screen.dart';
import 'student_bed_availability_screen.dart';
import 'student_features/favourites_screen.dart';
import 'student_features/student_complaints_screen.dart';
import 'student_features/student_search_screen.dart';
import 'parent/parent_announcements_screen.dart';
import 'parent/parent_attendance_screen.dart';
import 'parent/parent_emergency_screen.dart';
import 'parent/parent_fees_screen.dart';
import 'parent/parent_location_screen.dart';
import 'parent/parent_child_details_screen.dart';
import 'parent/parent_warden_chat_screen.dart';
import 'parent/parent_child_chat_screen.dart';
import 'parent/parent_notifications_screen.dart';
import 'parent/parent_profile_screen.dart';
import 'parent_features/parent_meetings_screen.dart';
import 'warden_features/warden_complaint_center_screen.dart';
import 'warden_features/warden_emergencies_screen.dart';
import 'warden_features/warden_leave_requests_screen.dart';
import 'warden_use_cases.dart' show WardenAttendanceScreen, WardenFeesScreen, WardenAnnouncementsScreen;

/// The authenticated StayBuddy AI assistant. The backend supplies the RAG
/// answer and only role-authorized account information for the current user.
class ChatbotScreen extends StatefulWidget {
  const ChatbotScreen({super.key, this.startWithVoice = false});

  /// Opened from a dashboard mic: start listening at once. What is said is
  /// sent as a normal chatbot message, so voice gets the same answers and
  /// the same actions (with the same confirm step) as typing.
  final bool startWithVoice;

  @override
  State<ChatbotScreen> createState() => _ChatbotScreenState();
}

class _ChatbotScreenState extends State<ChatbotScreen> {
  final Api _api = Api();
  final _composer = TextEditingController();
  final _scroll = ScrollController();
  List<Map<String, dynamic>> _sessions = const [];
  List<Map<String, dynamic>> _messages = const [];
  String? _sessionId;
  String? _role;
  String? _error;
  bool _loading = true;
  bool _sending = false;
  String _provider = 'ollama';
  http.Client? _activeClient;
  int _sequence = 0;
  // UC13: reply language and hostels that replies can link to.
  // 10.15: 'auto' answers in the language the user types in.
  String _language = 'auto';
  List<Map<String, dynamic>> _knownHostels = const [];

  @override
  void initState() {
    super.initState();
    _initialize();
    _loadKnownHostels();
  }

  Future<void> _loadKnownHostels() async {
    try {
      final rows = await _api.getJson('/api/hostels');
      if (mounted) setState(() => _knownHostels = _api.listOf(rows));
    } catch (_) {}
  }

  Future<void> _voiceInput() async {
    final text = await showVoiceInputSheet(
      context,
      title: _language == 'ur' || _language == 'roman_ur' ? 'بولیں' : 'Ask by voice',
      hint: _language == 'ur' || _language == 'roman_ur' ? 'مثال: میری بکنگ کا اسٹیٹس کیا ہے؟' : 'e.g. What is the status of my booking?',
      localeId: _language == 'ur' || _language == 'roman_ur' ? 'ur_PK' : 'en_US',
      confirmLabel: 'Send',
    );
    if (text == null || !mounted) return;
    _composer.text = text;
    await _send();
  }

  List<Widget> _replyLinks(String content) {
    if (_role != 'student') return const [];
    final lower = content.toLowerCase();
    final links = <Widget>[];
    for (final h in _knownHostels) {
      final name = h['name']?.toString() ?? '';
      final id = asInt(h['id']);
      if (name.length < 4 || id == null || !lower.contains(name.toLowerCase())) continue;
      links.add(ActionChip(
        avatar: const Icon(Icons.apartment_rounded, size: 16),
        label: Text('Open $name'),
        onPressed: () => Navigator.push(context, MaterialPageRoute(builder: (_) => HostelDetailScreen(id: id))),
      ));
      if (links.length >= 3) break;
    }
    if (RegExp(r'\bbooking|بکنگ').hasMatch(lower)) {
      links.add(ActionChip(
        avatar: const Icon(Icons.event_note_rounded, size: 16),
        label: const Text('My bookings'),
        onPressed: () => Navigator.push(context, MaterialPageRoute(builder: (_) => const MyBookingsScreen())),
      ));
    }
    return links;
  }

  @override
  void dispose() {
    _activeClient?.close();
    _composer.dispose();
    _scroll.dispose();
    super.dispose();
  }

  Future<void> _initialize() async {
    final role = await AuthStore.getRole();
    if (!mounted) return;
    if (!const {'student', 'parent', 'warden', 'owner'}.contains(role)) {
      setState(() {
        _role = role;
        _loading = false;
        _error = 'Sign in as a resident, guardian, warden, or owner to use your personal assistant.';
      });
      return;
    }
    setState(() => _role = role);
    await _loadSessions(openFirst: true);
    if (widget.startWithVoice && mounted && _error == null) await _voiceInput();
  }

  Future<void> _loadSessions({bool openFirst = false}) async {
    try {
      final records = await _api.getChatSessions();
      final sessions = records.map((item) => Map<String, dynamic>.from(item as Map)).toList();
      if (!mounted) return;
      setState(() {
        _sessions = sessions;
        _loading = false;
        _error = null;
      });
      if (openFirst && sessions.isNotEmpty) await _openSession(sessions.first['id'].toString());
    } catch (error) {
      if (mounted) setState(() { _loading = false; _error = _messageFor(error); });
    }
  }

  Future<void> _openSession(String id) async {
    if (_sending) return;
    try {
      setState(() => _loading = true);
      final records = await _api.getChatMessages(id);
      if (!mounted) return;
      setState(() {
        _sessionId = id;
        _messages = records.map((item) => Map<String, dynamic>.from(item as Map)).toList();
        _loading = false;
      });
      _scrollToBottom();
    } catch (error) {
      if (mounted) setState(() { _loading = false; _error = _messageFor(error); });
    }
  }

  Future<void> _newChat() async {
    if (_sending) return;
    try {
      setState(() => _loading = true);
      final result = await _api.createChatSession();
      final session = Map<String, dynamic>.from(result['session'] as Map);
      if (!mounted) return;
      setState(() {
        _sessions = [session, ..._sessions];
        _sessionId = session['id'].toString();
        _messages = const [];
        _loading = false;
      });
    } catch (error) {
      if (mounted) setState(() { _loading = false; _error = _messageFor(error); });
    }
  }

  Future<void> _rename(Map<String, dynamic> session) async {
    final controller = TextEditingController(text: session['title']?.toString() ?? '');
    final title = await showDialog<String>(
      context: context,
      useRootNavigator: false,
      builder: (context) => AlertDialog(
        title: const Text('Rename chat'),
        content: TextField(controller: controller, autofocus: true, maxLength: 160),
        actions: [
          TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.pop(context, controller.text.trim()), child: const Text('Save')),
        ],
      ),
    );
    controller.dispose();
    if (title == null || title.isEmpty) return;
    try {
      final result = await _api.renameChatSession(session['id'].toString(), title);
      final updated = Map<String, dynamic>.from(result['session'] as Map);
      if (!mounted) return;
      setState(() => _sessions = _sessions.map((item) => item['id'].toString() == updated['id'].toString() ? updated : item).toList());
    } catch (error) {
      _showError(_messageFor(error));
    }
  }

  Future<void> _delete(Map<String, dynamic> session) async {
    if (!await _confirm('Delete this chat and all messages? This cannot be undone.')) return;
    try {
      final id = session['id'].toString();
      await _api.deleteChatSession(id);
      if (!mounted) return;
      setState(() {
        _sessions = _sessions.where((item) => item['id'].toString() != id).toList();
        if (_sessionId == id) {
          _sessionId = null;
          _messages = const [];
        }
      });
    } catch (error) {
      _showError(_messageFor(error));
    }
  }

  Future<void> _send() async {
    final text = _composer.text.trim();
    if (text.isEmpty || _sending) return;
    if (_sessionId == null) await _newChat();
    final sessionId = _sessionId;
    if (sessionId == null || !mounted) return;

    final requestId = 'flutter-${DateTime.now().microsecondsSinceEpoch}-${Random().nextInt(1 << 20)}';
    final pendingId = 'pending-$requestId';
    final sequence = ++_sequence;
    final client = http.Client();
    setState(() {
      _composer.clear();
      _messages = [..._messages,
        {'id': requestId, 'role': 'user', 'content': text},
        {'id': pendingId, 'role': 'assistant', 'content': 'Thinking...', 'pending': true},
      ];
      _sending = true;
      _error = null;
      _activeClient = client;
    });
    _scrollToBottom();

    try {
      final result = await _api.sendChatMessage(
        sessionId: sessionId,
        message: text,
        requestId: requestId,
        provider: _provider,
        language: _language == 'auto' ? null : _language,
        client: client,
      );
      if (!mounted || sequence != _sequence) return;
      final assistant = Map<String, dynamic>.from(result['assistant_message'] as Map? ?? const {});
      final existingMetadata = assistant['metadata'] is Map
          ? Map<String, dynamic>.from(assistant['metadata'] as Map)
          : <String, dynamic>{};
      assistant['metadata'] = {...existingMetadata, ...result};
      setState(() => _messages = [..._messages.where((item) => item['id'] != pendingId), assistant]);
      await _loadSessions();
    } catch (error) {
      if (!mounted || sequence != _sequence) return;
      final stopped = _activeClient == null;
      setState(() => _messages = _messages.map((item) => item['id'] == pendingId
          ? {...item, 'content': stopped ? 'Response stopped.' : 'Could not get an answer: ${_messageFor(error)}', 'pending': false, 'error': !stopped}
          : item).toList());
    } finally {
      if (identical(_activeClient, client)) {
        client.close();
        if (mounted) setState(() { _activeClient = null; _sending = false; });
      }
    }
  }

  void _stop() {
    if (!_sending) return;
    ++_sequence;
    _activeClient?.close();
    setState(() {
      _activeClient = null;
      _sending = false;
      _messages = _messages.map((item) => item['pending'] == true
          ? {...item, 'content': 'Response stopped.', 'pending': false}
          : item).toList();
    });
  }

  Future<void> _performAction(Map<String, dynamic> action) async {
    final actionBody = action['body'] is Map ? Map<String, dynamic>.from(action['body'] as Map) : <String, dynamic>{};
    final prefill = action['prefill'] is Map ? Map<String, dynamic>.from(action['prefill'] as Map) : const <String, dynamic>{};
    for (final requiredField in List<String>.from(action['required_fields'] as List? ?? const [])) {
      final answer = await _prompt(_fieldLabel(requiredField), initial: prefill[requiredField]?.toString());
      if (answer == null || answer.trim().isEmpty) return;
      actionBody[requiredField] = answer.trim();
    }
    final label = action['label']?.toString() ?? 'do this';
    final what = label.isEmpty ? label : '${label[0].toLowerCase()}${label.substring(1)}';
    if (!await _confirm('Do you want me to $what?', urgent: action['urgent'] == true)) return;
    try {
      final result = await _api.executeAssistantAction({...action, 'body': actionBody});
      if (!mounted) return;
      final password = result['temporary_password']?.toString();
      final done = action['success_message']?.toString() ?? 'Done.';
      if (password != null && password.isNotEmpty) {
        await _showResult(done, 'Hostel access password for ${result['student_name'] ?? 'the resident'}:', password,
            'Share it with the resident privately. They use it in My Bookings to pick a bed.');
      } else {
        _showSuccess(done);
      }
    } catch (error) {
      _showError(_messageFor(error));
    }
  }

  String _fieldLabel(String field) => switch (field) {
        'description' => 'Describe the problem',
        'message' => 'Your reply',
        _ => 'Enter ${field.replaceAll('_', ' ')}',
      };

  Future<void> _showResult(String title, String label, String value, String hint) => showDialog<void>(
        context: context,
        useRootNavigator: false,
        builder: (context) => AlertDialog(
          title: Text(title),
          content: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text(label),
            const SizedBox(height: 8),
            SelectableText(value, style: GoogleFonts.dmSans(fontSize: 20, fontWeight: FontWeight.w800, color: AppTheme.tealMint)),
            const SizedBox(height: 8),
            Text(hint, style: const TextStyle(fontSize: 12)),
          ]),
          actions: [FilledButton(onPressed: () => Navigator.pop(context), child: const Text('OK'))],
        ),
      );

  /// Opens the screen a "navigate" suggestion points to. Returns false for
  /// targets this role can't open from chat (the button is then hidden).
  bool _canOpen(Map<String, dynamic> action) => _screenFor(action) != null;

  Widget? _screenFor(Map<String, dynamic> action) {
    final hostelName = action['hostel_name']?.toString() ?? '';
    final hostelId = asInt(action['hostel_id']);
    switch (action['target']?.toString()) {
      case 'owner_credentials':
      case 'owner_bookings':
        return _role == 'owner' ? OwnerCredentialsScreen(hostelName: hostelName) : null;
      case 'owner_rooms':
        return _role == 'owner' ? OwnerRoomsScreen(hostelName: hostelName) : null;
      case 'owner_students':
        return _role == 'owner' ? OwnerStudentsScreen(hostelName: hostelName) : null;
      case 'owner_wardens':
        return _role == 'owner' ? OwnerWardensScreen(hostelName: hostelName) : null;
      case 'owner_add_warden':
        if (_role != 'owner') return null;
        return hostelId != null ? AddWardenScreen(hostelId: hostelId, hostelName: hostelName) : OwnerWardensScreen(hostelName: hostelName);
      case 'owner_fees':
        return _role == 'owner' ? OwnerFeesScreen(hostelName: hostelName) : null;
      case 'owner_complaints':
        return _role == 'owner' ? OwnerComplaintsScreen(hostelName: hostelName) : null;
      case 'hostel_search':
        return _role == 'student' ? const StudentSearchScreen() : null;
      case 'hostel_details':
        return hostelId == null ? null : HostelDetailScreen(id: hostelId);
      case 'my_bookings':
        return _role == 'student' ? const MyBookingsScreen() : null;
      case 'complaints':
        return _role == 'student' ? const StudentComplaintsScreen() : null;
      case 'favourites':
        return _role == 'student' ? const FavouritesScreen() : null;
      case 'room_change':
        return _role == 'student' && hostelId != null ? StudentBedAvailabilityScreen(hostelId: hostelId, hostelName: hostelName) : null;
      // Parent screens (only for parents).
      case 'parent_fees':
        return _role == 'parent' ? const ParentFeesScreen() : null;
      case 'parent_attendance':
        return _role == 'parent' ? const ParentAttendanceScreen() : null;
      case 'parent_location':
        return _role == 'parent' ? const ParentLocationScreen() : null;
      case 'parent_announcements':
        return _role == 'parent' ? const ParentAnnouncementsScreen() : null;
      case 'parent_meetings':
        return _role == 'parent' ? const ParentMeetingsScreen() : null;
      case 'parent_emergency':
        return _role == 'parent' ? const ParentEmergencyScreen() : null;
      case 'parent_child_details':
        return _role == 'parent' ? const ParentChildDetailsScreen() : null;
      case 'parent_chat_warden':
        return _role == 'parent' ? const ParentWardenChatScreen() : null;
      case 'parent_chat_child':
        return _role == 'parent' ? const ParentChildChatScreen() : null;
      case 'parent_notifications':
        return _role == 'parent' ? const ParentNotificationsScreen() : null;
      case 'parent_profile':
        return _role == 'parent' ? const ParentProfileScreen() : null;
      // Warden screens (only for wardens).
      case 'warden_complaints':
        return _role == 'warden' ? const WardenComplaintCenterScreen() : null;
      case 'warden_leave_requests':
        return _role == 'warden' ? const WardenLeaveRequestsScreen() : null;
      case 'warden_emergencies':
        return _role == 'warden' ? const WardenEmergenciesScreen() : null;
      case 'warden_attendance':
        return _role == 'warden' ? WardenAttendanceScreen(hostelName: hostelName) : null;
      case 'warden_fee_receipts':
        return _role == 'warden' ? WardenFeesScreen(hostelName: hostelName) : null;
      case 'warden_announcements':
        return _role == 'warden' ? WardenAnnouncementsScreen(hostelName: hostelName) : null;
      default:
        return null;
    }
  }

  void _open(Map<String, dynamic> action) {
    final screen = _screenFor(action);
    if (screen != null) Navigator.push(context, MaterialPageRoute(builder: (_) => screen));
  }

  Future<void> _feedback(int id, bool helpful) async {
    try {
      await _api.submitChatFeedback(id, helpful: helpful);
      _showSuccess('Thanks for your feedback.');
    } catch (error) {
      _showError(_messageFor(error));
    }
  }

  Future<bool> _confirm(String text, {bool urgent = false}) async => await showDialog<bool>(
    context: context,
    useRootNavigator: false,
    builder: (context) => AlertDialog(title: const Text('Please confirm'), content: Text(text), actions: [
      TextButton(onPressed: () => Navigator.pop(context, false), child: const Text('No, cancel')),
      FilledButton(
        style: urgent ? FilledButton.styleFrom(backgroundColor: Colors.red.shade700) : null,
        onPressed: () => Navigator.pop(context, true),
        child: const Text('Yes, do it'),
      ),
    ]),
  ) ?? false;

  Future<String?> _prompt(String label, {String? initial}) async {
    final controller = TextEditingController(text: initial ?? '');
    final value = await showDialog<String>(
      context: context,
      useRootNavigator: false,
      builder: (context) => AlertDialog(title: Text(label), content: TextField(controller: controller, autofocus: true, maxLines: 3), actions: [
        TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel')),
        FilledButton(onPressed: () => Navigator.pop(context, controller.text), child: const Text('Continue')),
      ]),
    );
    controller.dispose();
    return value;
  }

  void _scrollToBottom() => WidgetsBinding.instance.addPostFrameCallback((_) {
    if (_scroll.hasClients) _scroll.animateTo(_scroll.position.maxScrollExtent, duration: const Duration(milliseconds: 250), curve: Curves.easeOut);
  });

  String _messageFor(Object error) => error.toString().replaceFirst('Exception: ', '');
  void _showError(String text) => ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(text), backgroundColor: Colors.red.shade700));
  void _showSuccess(String text) => ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(text), backgroundColor: AppTheme.teal));

  @override
  Widget build(BuildContext context) => ResponsiveShell(
    child: VideoBackground(
      assetPath: 'assets/images/background.mp4',
      overlayOpacity: 0.18,
      tintColor: AppTheme.tealDeep,
      tintOpacity: 0.54,
      child: Scaffold(
      backgroundColor: Colors.transparent,
      appBar: AppBar(
        backgroundColor: const Color(0xE6074D50),
        foregroundColor: Colors.white,
        elevation: 0,
        titleTextStyle: GoogleFonts.dmSans(
          color: Colors.white,
          fontWeight: FontWeight.w800,
          fontSize: 18,
        ),
        // This screen is opened from each actor's dashboard.  An explicit
        // back button takes the user to that same dashboard; the chat drawer
        // remains available through the menu button on the right.
        automaticallyImplyLeading: false,
        leading: IconButton(
          icon: const Icon(Icons.arrow_back),
          tooltip: 'Back to dashboard',
          onPressed: () => Navigator.of(context).maybePop(),
        ),
        title: Row(children: [
          Container(
            width: 38,
            height: 38,
            decoration: BoxDecoration(
              color: AppTheme.tealMint.withOpacity(.15),
              borderRadius: BorderRadius.circular(13),
              border: Border.all(color: AppTheme.tealMint.withOpacity(.28)),
            ),
            child: const Icon(Icons.auto_awesome_rounded, color: AppTheme.tealMint, size: 20),
          ),
          const SizedBox(width: 11),
          Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, mainAxisAlignment: MainAxisAlignment.center, children: [
            const Text('StayBuddy AI Assistant', maxLines: 1, overflow: TextOverflow.ellipsis),
            Text(_role == null ? 'Loading account...' : '${_role![0].toUpperCase()}${_role!.substring(1)} assistant', style: TextStyle(fontSize: 11, color: Colors.white.withOpacity(.78))),
          ])),
        ]),
        actions: [
          // 10.15: reply language. Auto answers in the language the user
          // writes in (English, اردو or Roman Urdu); the others force one.
          PopupMenuButton<String>(
            tooltip: 'Reply language',
            initialValue: _language,
            color: const Color(0xFF063B3D),
            onSelected: (value) => setState(() => _language = value),
            itemBuilder: (_) => [
              for (final o in const [('auto', 'Auto (same as my message)'), ('en', 'English'), ('ur', 'اردو (Urdu)'), ('roman_ur', 'Roman Urdu')])
                PopupMenuItem(value: o.$1, child: Text(o.$2, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 14, fontWeight: o.$1 == _language ? FontWeight.w800 : FontWeight.w500))),
            ],
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 10),
              child: Row(mainAxisSize: MainAxisSize.min, children: [
                const Icon(Icons.translate_rounded, size: 17, color: Colors.white),
                const SizedBox(width: 5),
                Text(switch (_language) { 'en' => 'EN', 'ur' => 'اردو', 'roman_ur' => 'Roman', _ => 'Auto' }, style: const TextStyle(fontWeight: FontWeight.w700, color: Colors.white)),
              ]),
            ),
          ),
          if (_role != null)
            Builder(builder: (buttonContext) => IconButton(
              onPressed: () => Scaffold.of(buttonContext).openDrawer(),
              tooltip: 'Saved chats',
              icon: const Icon(Icons.menu),
            )),
          IconButton(onPressed: _sending ? _stop : _newChat, tooltip: _sending ? 'Stop response' : 'New chat', icon: Icon(_sending ? Icons.stop_circle_outlined : Icons.add_comment_outlined)),
        ],
      ),
      drawer: _role == null ? null : _drawer(),
      body: Center(child: ConstrainedBox(
        constraints: BoxConstraints(maxWidth: ResponsiveShell.isWebPreview(context) ? 960 : double.infinity),
        child: Padding(
        padding: EdgeInsets.all(ResponsiveShell.isWebPreview(context) ? 12 : 0),
        child: Container(
          width: double.infinity,
          clipBehavior: Clip.antiAlias,
          decoration: BoxDecoration(
            gradient: const LinearGradient(
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
              colors: [Color(0xD9065554), Color(0xE600292C), Color(0xD9044445)],
            ),
            borderRadius: BorderRadius.circular(ResponsiveShell.isWebPreview(context) ? 26 : 0),
            border: ResponsiveShell.isWebPreview(context)
                ? Border.all(color: AppTheme.tealMint.withOpacity(.20))
                : null,
            boxShadow: ResponsiveShell.isWebPreview(context)
                ? [BoxShadow(color: Colors.black.withOpacity(.18), blurRadius: 24, offset: const Offset(0, 9))]
                : const [],
          ),
          child: _loading
              ? const Center(child: CircularProgressIndicator(color: AppTheme.tealMint))
              : _role == null ||
                      (_error != null && _sessions.isEmpty && _messages.isEmpty)
                  ? _errorView()
                  : Column(children: [
                      if (_error != null) _errorBanner(),
                      _providerBar(),
                      Expanded(
                        child: _messages.isEmpty ? _emptyChat() : _chatList(),
                      ),
                      _composerBar(),
                    ]),
        ),
      )),
    ),
    ),
    ),
  );

  Widget _drawer() => Drawer(
    backgroundColor: const Color(0xFF062F32),
    child: SafeArea(child: Column(children: [
    Padding(padding: const EdgeInsets.fromLTRB(18, 18, 12, 14), child: Row(children: [
      Container(width: 42, height: 42, decoration: BoxDecoration(color: AppTheme.tealMint.withOpacity(.14), borderRadius: BorderRadius.circular(14)), child: const Icon(Icons.forum_rounded, color: AppTheme.tealMint)),
      const SizedBox(width: 12),
      const Expanded(child: Text('Your chats', style: TextStyle(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w800))),
      IconButton(tooltip: 'New chat', onPressed: _newChat, icon: const Icon(Icons.add_rounded, color: AppTheme.tealMint)),
    ])),
    Expanded(child: _sessions.isEmpty
        ? const Center(child: Text('No saved chats yet.', style: TextStyle(color: Colors.white60)))
        : ListView.builder(padding: const EdgeInsets.symmetric(horizontal: 10), itemCount: _sessions.length, itemBuilder: (context, index) {
            final session = _sessions[index];
            return ListTile(
              selected: session['id'].toString() == _sessionId,
              selectedTileColor: AppTheme.tealMint.withOpacity(.12),
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
              leading: const Icon(Icons.chat_bubble_outline_rounded, color: AppTheme.tealMint),
              title: Text(session['title']?.toString() ?? 'Untitled chat', maxLines: 1, overflow: TextOverflow.ellipsis, style: const TextStyle(color: Colors.white, fontSize: 13)),
              onTap: () { Navigator.pop(context); _openSession(session['id'].toString()); },
              trailing: PopupMenuButton<String>(iconColor: Colors.white70, color: const Color(0xFF0A4848), onSelected: (value) => value == 'rename' ? _rename(session) : _delete(session), itemBuilder: (_) => const [
                PopupMenuItem(value: 'rename', child: Text('Rename', style: TextStyle(color: Colors.white))),
                PopupMenuItem(value: 'delete', child: Text('Delete', style: TextStyle(color: Colors.white))),
              ]),
            );
          })),
  ])));

  Widget _errorView() => Center(
        child: Container(
          margin: const EdgeInsets.all(24),
          padding: const EdgeInsets.all(26),
          constraints: const BoxConstraints(maxWidth: 480),
          decoration: BoxDecoration(
            color: const Color(0xC9003032),
            borderRadius: BorderRadius.circular(24),
            border: Border.all(color: AppTheme.tealMint.withOpacity(.22)),
          ),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            Container(width: 58, height: 58, decoration: BoxDecoration(color: AppTheme.tealMint.withOpacity(.12), borderRadius: BorderRadius.circular(18)), child: const Icon(Icons.lock_outline_rounded, size: 29, color: AppTheme.tealMint)),
            const SizedBox(height: 15),
            Text(_error ?? 'Unable to open assistant.', textAlign: TextAlign.center, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 14, height: 1.45)),
            const SizedBox(height: 18),
            FilledButton.icon(onPressed: _initialize, icon: const Icon(Icons.refresh_rounded), label: const Text('Try again')),
          ]),
        ),
      );

  Widget _errorBanner() => Container(
        width: double.infinity,
        margin: const EdgeInsets.fromLTRB(16, 10, 16, 0),
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 11),
        decoration: BoxDecoration(
          color: const Color(0xFF482B2C),
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: const Color(0xFFFF9A9A).withOpacity(.28)),
        ),
        child: Row(children: [
          const Icon(Icons.info_outline_rounded, color: Color(0xFFFFB1A8), size: 18),
          const SizedBox(width: 9),
          Expanded(child: Text(_error!, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 12, height: 1.35))),
        ]),
      );

  Widget _providerBar() => Padding(
        padding: const EdgeInsets.fromLTRB(20, 16, 20, 8),
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 11),
          decoration: BoxDecoration(
            color: Colors.white.withOpacity(.075),
            borderRadius: BorderRadius.circular(16),
            border: Border.all(color: AppTheme.tealMint.withOpacity(.20)),
          ),
          child: Row(children: [
            Container(width: 29, height: 29, decoration: BoxDecoration(color: AppTheme.tealMint.withOpacity(.13), borderRadius: BorderRadius.circular(10)), child: const Icon(Icons.verified_user_outlined, size: 16, color: AppTheme.tealMint)),
            const SizedBox(width: 10),
            Expanded(child: Text('Answers use only records you are authorized to access.', style: GoogleFonts.dmSans(fontSize: 12, height: 1.3, color: Colors.white.withOpacity(.92)))),
          ]),
        ),
      );

  Widget _emptyChat() {
    final suggestions = switch (_role) {
      'warden' => ['How many residents are present today?', 'Show pending attendance appeals', 'Show the booking queue'],
      'owner' => ['How many residents are in my hostels?', 'Show my fee summary'],
      'parent' => ["When is my child's next fee due?", "Show my child's attendance", 'Notify me when my child returns'],
      _ => ['How do I book a hostel?', 'Show my due payments', 'What is my attendance status?'],
    };
    final roleLabel = _role == null ? 'PERSONAL ASSISTANT' : '${_role!.toUpperCase()} ASSISTANT';
    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(24),
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 760),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            Container(
              width: 76,
              height: 76,
              decoration: BoxDecoration(
                gradient: const LinearGradient(colors: [Color(0xFF21AA91), Color(0xFF087471)]),
                borderRadius: BorderRadius.circular(25),
                boxShadow: [BoxShadow(color: AppTheme.tealMint.withOpacity(.20), blurRadius: 24, spreadRadius: 1)],
              ),
              child: const Icon(Icons.auto_awesome_rounded, color: Colors.white, size: 36),
            ),
            const SizedBox(height: 17),
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 6),
              decoration: BoxDecoration(color: AppTheme.tealMint.withOpacity(.10), borderRadius: BorderRadius.circular(20), border: Border.all(color: AppTheme.tealMint.withOpacity(.20))),
              child: Text(roleLabel, style: GoogleFonts.dmSans(color: AppTheme.tealMint, fontSize: 9, fontWeight: FontWeight.w800, letterSpacing: 1.1)),
            ),
            const SizedBox(height: 12),
            Text('How can I help?', style: GoogleFonts.dmSans(fontSize: 24, fontWeight: FontWeight.w800, color: Colors.white)),
            const SizedBox(height: 7),
            Text('Ask about StayBuddy or your own authorized records.', textAlign: TextAlign.center, style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 13, height: 1.4)),
            const SizedBox(height: 25),
            Wrap(
              alignment: WrapAlignment.center,
              spacing: 10,
              runSpacing: 10,
              children: suggestions.map((item) => OutlinedButton(
                style: OutlinedButton.styleFrom(
                  foregroundColor: Colors.white,
                  backgroundColor: Colors.white.withOpacity(.055),
                  side: BorderSide(color: AppTheme.tealMint.withOpacity(.40)),
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 13),
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
                ),
                onPressed: () { _composer.text = item; _send(); },
                child: Text(item, textAlign: TextAlign.center, style: GoogleFonts.dmSans(fontSize: 12, fontWeight: FontWeight.w600)),
              )).toList(),
            ),
          ]),
        ),
      ),
    );
  }

  Widget _chatList() => ListView.builder(
        controller: _scroll,
        padding: const EdgeInsets.fromLTRB(22, 18, 22, 20),
        itemCount: _messages.length,
        itemBuilder: (context, index) => _bubble(_messages[index]),
      );

  Widget _bubble(Map<String, dynamic> message) {
    final assistant = message['role'] == 'assistant';
    final metadata = message['metadata'] is Map ? Map<String, dynamic>.from(message['metadata'] as Map) : <String, dynamic>{};
    final allActions = (metadata['actions'] as List? ?? const []).whereType<Map>().map((item) => Map<String, dynamic>.from(item)).toList();
    final actions = allActions.where((item) => item['type'] == 'api').toList();
    // Round 19c: call buttons open the phone dialer.
    final calls = allActions.where((item) => item['type'] == 'call' && (item['phone']?.toString().isNotEmpty ?? false)).take(2).toList();
    final seenTargets = <String>{};
    final screens = allActions
        .where((item) => item['type'] == 'navigate' && _canOpen(item) && seenTargets.add('${item['target']}:${item['hostel_id'] ?? ''}'))
        .take(4)
        .toList();
    final id = int.tryParse(message['id']?.toString() ?? '');
    return Align(
      alignment: assistant ? Alignment.centerLeft : Alignment.centerRight,
      child: Container(
        constraints: const BoxConstraints(maxWidth: 780),
        margin: const EdgeInsets.only(bottom: 15),
        padding: const EdgeInsets.fromLTRB(17, 14, 17, 10),
        decoration: BoxDecoration(
          gradient: assistant
              ? const LinearGradient(colors: [Color(0xE6104B4B), Color(0xE6093B3D)])
              : const LinearGradient(begin: Alignment.topLeft, end: Alignment.bottomRight, colors: [Color(0xFF138D82), Color(0xFF08746F)]),
          borderRadius: BorderRadius.only(
            topLeft: const Radius.circular(21),
            topRight: const Radius.circular(21),
            bottomLeft: Radius.circular(assistant ? 7 : 21),
            bottomRight: Radius.circular(assistant ? 21 : 7),
          ),
          border: Border.all(color: AppTheme.tealMint.withOpacity(assistant ? .20 : .38)),
          boxShadow: [BoxShadow(color: Colors.black.withOpacity(.12), blurRadius: 14, offset: const Offset(0, 5))],
        ),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          if (assistant) ...[
            Row(children: [
              Container(width: 23, height: 23, decoration: BoxDecoration(color: AppTheme.tealMint.withOpacity(.16), borderRadius: BorderRadius.circular(8)), child: const Icon(Icons.auto_awesome_rounded, color: AppTheme.tealMint, size: 14)),
              const SizedBox(width: 8),
              Text('StayBuddy AI', style: GoogleFonts.dmSans(color: AppTheme.tealMint, fontSize: 10, fontWeight: FontWeight.w800)),
              if (message['pending'] == true) ...[
                const SizedBox(width: 8),
                const SizedBox(width: 12, height: 12, child: CircularProgressIndicator(strokeWidth: 1.8, color: AppTheme.tealMint)),
              ],
            ]),
            const SizedBox(height: 9),
          ],
          if (assistant && message['pending'] != true)
            ChatReplyText(message['content']?.toString() ?? '', textDirection: _directionOf(message['content']?.toString() ?? ''))
          else
            Text(message['content']?.toString() ?? '', textDirection: _directionOf(message['content']?.toString() ?? ''), style: GoogleFonts.dmSans(height: 1.5, fontSize: 13, color: Colors.white)),
          if (assistant && actions.isNotEmpty) ...[
            const SizedBox(height: 12),
            Wrap(spacing: 8, runSpacing: 8, children: actions.map((action) => OutlinedButton.icon(
              onPressed: () => _performAction(action),
              style: action['urgent'] == true
                  ? OutlinedButton.styleFrom(foregroundColor: Colors.white, backgroundColor: Colors.red.shade700, side: BorderSide.none)
                  : OutlinedButton.styleFrom(foregroundColor: Colors.white, backgroundColor: AppTheme.teal.withOpacity(.55), side: const BorderSide(color: AppTheme.tealMint)),
              icon: const Icon(Icons.verified_user_outlined, size: 16),
              label: Text(action['label']?.toString() ?? 'Confirm action'),
            )).toList()),
          ],
          if (assistant && calls.isNotEmpty) ...[
            const SizedBox(height: 10),
            Wrap(spacing: 8, runSpacing: 8, children: calls.map((action) => FilledButton.icon(
              onPressed: () async {
                final uri = Uri(scheme: 'tel', path: action['phone'].toString());
                final ok = await launchUrl(uri);
                if (!ok && mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Call ${action['phone']} from your phone.')));
              },
              style: FilledButton.styleFrom(backgroundColor: AppTheme.teal, foregroundColor: Colors.white),
              icon: const Icon(Icons.call_rounded, size: 16),
              label: Text(action['label']?.toString() ?? 'Call'),
            )).toList()),
          ],
          if (assistant && screens.isNotEmpty) ...[
            const SizedBox(height: 10),
            Wrap(spacing: 8, runSpacing: 8, children: screens.map((action) => ActionChip(
              avatar: const Icon(Icons.open_in_new_rounded, size: 16),
              label: Text(action['label']?.toString() ?? 'Open'),
              onPressed: () => _open(action),
            )).toList()),
          ],
          if (assistant && message['pending'] != true) ...[
            Builder(builder: (_) {
              final links = _replyLinks(message['content']?.toString() ?? '');
              if (links.isEmpty) return const SizedBox.shrink();
              return Padding(padding: const EdgeInsets.only(top: 10), child: Wrap(spacing: 8, runSpacing: 8, children: links));
            }),
          ],
          if (assistant && id != null && message['pending'] != true) Row(mainAxisSize: MainAxisSize.min, children: [
            IconButton(tooltip: 'Helpful', visualDensity: VisualDensity.compact, onPressed: () => _feedback(id, true), icon: const Icon(Icons.thumb_up_outlined, size: 16, color: AppTheme.tealMint)),
            IconButton(tooltip: 'Not helpful', visualDensity: VisualDensity.compact, onPressed: () => _feedback(id, false), icon: const Icon(Icons.thumb_down_outlined, size: 16, color: AppTheme.tealMint)),
          ]),
        ]),
      ),
    );
  }

  static final _urduScript = RegExp(r'[؀-ۿ]');
  TextDirection _directionOf(String text) => _urduScript.hasMatch(text) ? TextDirection.rtl : TextDirection.ltr;

  Widget _composerBar() => SafeArea(
    top: false,
    child: Container(
      padding: const EdgeInsets.fromLTRB(20, 12, 20, 16),
      decoration: BoxDecoration(
        color: const Color(0xE6063436),
        border: Border(top: BorderSide(color: Colors.white.withOpacity(.13))),
      ),
      child: Row(
        children: [
          Expanded(
            child: Container(
              child: TextField(
                controller: _composer,
                // Urdu typed here flows right-to-left automatically.
                textDirection: _directionOf(_composer.text),
                onChanged: (_) => setState(() {}),
                minLines: 1,
                maxLines: 5,
                enabled: !_sending,
                cursorColor: AppTheme.tealMint,
                style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13),
                textInputAction: TextInputAction.send,
                onSubmitted: (_) => _send(),
                decoration: InputDecoration(
                  contentPadding: const EdgeInsets.symmetric(horizontal: 17, vertical: 14),
                  hintText: 'Ask your StayBuddy assistant...',
                  hintStyle: GoogleFonts.dmSans(color: Colors.white54, fontSize: 12),
                  filled: true,
                  fillColor: const Color(0xA5001F22),
                  prefixIcon: const Icon(Icons.chat_bubble_outline_rounded, color: AppTheme.tealMint, size: 19),
                  enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(18), borderSide: BorderSide(color: Colors.white.withOpacity(.13))),
                  focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(18), borderSide: BorderSide(color: AppTheme.tealMint.withOpacity(.75), width: 1.3)),
                  disabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(18), borderSide: BorderSide(color: Colors.white.withOpacity(.08))),
                ),
              ),
            ),
          ),
          const SizedBox(width: 6),
          IconButton(
            onPressed: _sending ? null : _voiceInput,
            tooltip: 'Voice input',
            icon: const Icon(Icons.mic_rounded, color: AppTheme.tealMint),
          ),
          const SizedBox(width: 3),
          Container(
            decoration: BoxDecoration(
              gradient: const LinearGradient(colors: [Color(0xFF16A18D), Color(0xFF08756F)]),
              shape: BoxShape.circle,
              boxShadow: [BoxShadow(color: AppTheme.tealMint.withOpacity(.18), blurRadius: 12, offset: const Offset(0, 4))],
            ),
            child: IconButton(
              onPressed: _sending ? _stop : _send,
              color: Colors.white,
              icon: Icon(_sending ? Icons.stop : Icons.send),
              tooltip: _sending ? 'Stop response' : 'Send',
            ),
          ),
        ],
      ),
    ),
  );
}
