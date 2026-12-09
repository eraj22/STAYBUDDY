import 'package:flutter/material.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:speech_to_text/speech_to_text.dart' as speech_to_text;
import 'package:url_launcher/url_launcher.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/parent/parent_portal.dart';
import '../../widgets/responsive_shell.dart';
import '../../widgets/video_background.dart';
import '../../services/parent_push_notifications.dart';

import 'parent_child_details_screen.dart';
import 'parent_fees_screen.dart';
import 'parent_attendance_screen.dart';
import 'parent_location_screen.dart';
import '../chatbot_screen.dart';
import 'parent_warden_chat_screen.dart';
import 'parent_child_chat_screen.dart';
import 'parent_announcements_screen.dart';
import 'parent_emergency_screen.dart';
import 'parent_notifications_screen.dart';
import 'parent_profile_screen.dart';
import 'package:shared_preferences/shared_preferences.dart';
import '../parent_features/parent_child_switcher.dart';
import '../parent_features/parent_meetings_screen.dart';

class ParentDashboardScreen extends StatefulWidget {
  const ParentDashboardScreen({super.key});

  @override
  State<ParentDashboardScreen> createState() => _ParentDashboardScreenState();
}

class _ParentDashboardScreenState extends State<ParentDashboardScreen> {
  final GlobalKey<NavigatorState> _parentNavigatorKey =
      GlobalKey<NavigatorState>();

  static const Color background = AppTheme.tealDeep;
  static const Color darkTeal = AppTheme.tealDark;
  static const Color teal = AppTheme.teal;
  static const Color mint = AppTheme.tealMint;
  static const Color green = Color(0xFF35EE96);
  static const Color red = Color(0xFFFF6B6B);

  Map<String, dynamic> _child = const {};
  Map<String, dynamic> _booking = const {};
  Map<String, dynamic>? _todayAttendance;
  // P-1: all linked children (selected first). P-6: real fee-due reminder.
  List<Map<String, dynamic>> _children = const [];
  Map<String, dynamic>? _feeReminder;

  @override
  void initState() {
    super.initState();
    _loadLinkedChild();
    _loadUnread();
    ParentPushNotifications.instance.initialize().catchError((_) {});
  }

  /// Unread count across every notification type, shown on the bell.
  int _unread = 0;

  Future<void> _loadUnread() async {
    try {
      final rows = await Api().getNotifications();
      final count = rows.whereType<Map>().where((r) => r['read_at'] == null).length;
      if (mounted) setState(() => _unread = count);
    } catch (_) {}
  }

  Future<void> _loadLinkedChild() async {
    try {
      final children = await Api().getParentChildren();
      if (mounted) {
        setState(() => _children = children.whereType<Map>().map((c) => Map<String, dynamic>.from(c)).toList());
      }
      if (children.isEmpty) {
        return;
      }

      final firstChild = Map<String, dynamic>.from(children.first as Map);
      final studentId = int.tryParse(firstChild['id']?.toString() ?? '');
      Map<String, dynamic> child = firstChild;
      Map<String, dynamic> booking = const {};
      Map<String, dynamic>? attendance;
      if (studentId != null) {
        final overview = await Api().getParentChildOverview(studentId);
        final student = overview['student'];
        if (student is Map) child = Map<String, dynamic>.from(student);
        final bookings = overview['bookings'];
        final attendanceData = overview['today_attendance'];
        attendance = attendanceData is Map
            ? Map<String, dynamic>.from(attendanceData)
            : null;
        if (bookings is List && bookings.isNotEmpty) {
          final preferred = bookings.cast<dynamic>().firstWhere(
            (item) => item is Map && item['status'] == 'confirmed',
            orElse: () => bookings.first,
          );
          if (preferred is Map) booking = Map<String, dynamic>.from(preferred);
        }
      }

      if (mounted) {
        setState(() {
          _child = child;
          _booking = booking;
          _todayAttendance = attendance;
        });
      }
      if (studentId != null) _loadFeeReminder(studentId);
    } catch (_) {
      // The screen stays usable; it simply shows no linked child until the
      // backend is available again.
    }
  }

  Future<void> _loadFeeReminder(int studentId) async {
    try {
      final reminders = await Api().parentFeeReminders();
      final mine = reminders.where((r) => r['student_user_id']?.toString() == '$studentId').toList();
      Map<String, dynamic>? reminder = mine.isEmpty ? null : mine.first;
      if (reminder != null) {
        final prefs = await SharedPreferences.getInstance();
        final snoozedUntil = DateTime.tryParse(prefs.getString('fee_reminder_snooze_${reminder['invoice_id']}') ?? '');
        if (snoozedUntil != null && snoozedUntil.isAfter(DateTime.now())) reminder = null;
      }
      if (mounted) setState(() => _feeReminder = reminder);
    } catch (_) {
      if (mounted) setState(() => _feeReminder = null);
    }
  }

  Future<void> _snoozeFeeReminder() async {
    final id = _feeReminder?['invoice_id'];
    if (id == null) return;
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString('fee_reminder_snooze_$id', DateTime.now().add(const Duration(days: 1)).toIso8601String());
    if (!mounted) return;
    setState(() => _feeReminder = null);
    ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('We will remind you again tomorrow.')));
  }

  Future<void> _switchChild(int id) async {
    await Api().selectParentChild(id);
    await _loadLinkedChild();
  }

  String get _childName => _child['name']?.toString() ?? 'No linked resident';
  String get _programme =>
      _child['department']?.toString().trim().isNotEmpty == true
      ? _child['department'].toString()
      : 'Resident profile';
  String get _university =>
      _child['university']?.toString().trim().isNotEmpty == true
      ? _child['university'].toString()
      : _booking['hostel_name']?.toString() ?? 'Hostel details unavailable';
  String get _roomLabel => _booking['room_number'] == null
      ? 'Room not assigned'
      : 'Room ${_booking['room_number']}';
  String get _bedLabel => _booking['bed_number'] == null
      ? 'Bed not assigned'
      : 'Bed ${_booking['bed_number']}';
  String get _attendanceDirection =>
      _todayAttendance?['direction']?.toString().toLowerCase() ?? '';
  bool get _hasAttendanceScan => _attendanceDirection == 'in' || _attendanceDirection == 'out';
  bool get _isInsideHostel => _attendanceDirection == 'in';

  String? _voiceSessionId;

  /// Screens the assistant's "open" buttons can lead to from the parent portal.
  Widget? _parentScreenFor(String? target) => switch (target) {
        'parent_location' => const ParentLocationScreen(),
        'parent_attendance' => const ParentAttendanceScreen(),
        'parent_fees' => const ParentFeesScreen(),
        'parent_child_details' => const ParentChildDetailsScreen(),
        'parent_announcements' => const ParentAnnouncementsScreen(),
        'parent_emergency' => const ParentEmergencyScreen(),
        'parent_chat_warden' => const ParentWardenChatScreen(),
        'parent_chat_child' => const ParentChildChatScreen(),
        'parent_notifications' => const ParentNotificationsScreen(),
        'parent_profile' => const ParentProfileScreen(),
        'parent_meetings' => const ParentMeetingsScreen(),
        _ => null,
      };

  /// Markdown-free text for the voice panel and text-to-speech.
  String _plainAnswer(String text) => text
      .replaceAll('**', '')
      .replaceAll(RegExp(r'^\s*[-*•]\s+', multiLine: true), '')
      .replaceAll(RegExp(r'\n{3,}'), '\n\n')
      .trim();

  void _openScreen(Widget screen) {
    _parentNavigatorKey.currentState?.push(
      MaterialPageRoute(builder: (_) => screen),
    );
  }

  // The chat screen has its own Child / Warden switch, so the Chat tile opens
  // it directly instead of asking first.
  Future<void> _openChatChooser() async => _openScreen(const ParentChildChatScreen());

  // ignore: unused_element
  Future<void> _openChatChooserSheet() async {
    await showModalBottomSheet<void>(
      context: context,
      backgroundColor: Colors.transparent,
      isScrollControlled: true,
      builder: (sheetContext) => SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 520),
            child: Container(
              margin: const EdgeInsets.all(14),
              padding: const EdgeInsets.fromLTRB(20, 12, 20, 20),
              decoration: BoxDecoration(
                gradient: const LinearGradient(
                  begin: Alignment.topLeft,
                  end: Alignment.bottomRight,
                  colors: [Color(0xFF075D59), Color(0xFF063B3D)],
                ),
                borderRadius: BorderRadius.circular(26),
                border: Border.all(color: mint.withOpacity(.28)),
                boxShadow: [
                  BoxShadow(
                    color: Colors.black.withOpacity(.30),
                    blurRadius: 28,
                    offset: const Offset(0, 10),
                  ),
                ],
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Center(
                    child: Container(
                      width: 42,
                      height: 4,
                      decoration: BoxDecoration(
                        color: Colors.white38,
                        borderRadius: BorderRadius.circular(4),
                      ),
                    ),
                  ),
                  const SizedBox(height: 18),
                  Text(
                    'Start a chat',
                    style: GoogleFonts.dmSans(
                      color: Colors.white,
                      fontSize: 20,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                  const SizedBox(height: 5),
                  Text(
                    'Choose who you would like to contact.',
                    style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 12),
                  ),
                  const SizedBox(height: 17),
                  _chatContactTile(
                    sheetContext,
                    icon: Icons.person_rounded,
                    title: _childName,
                    subtitle: 'Private chat with your child',
                    onTap: () => _openScreen(const ParentChildChatScreen()),
                  ),
                  const SizedBox(height: 10),
                  _chatContactTile(
                    sheetContext,
                    icon: Icons.support_agent_rounded,
                    title: 'Hostel warden',
                    subtitle: 'Contact the hostel team',
                    onTap: () => _openScreen(const ParentWardenChatScreen()),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _chatContactTile(
    BuildContext sheetContext, {
    required IconData icon,
    required String title,
    required String subtitle,
    required VoidCallback onTap,
  }) => Material(
        color: Colors.white.withOpacity(.055),
        borderRadius: BorderRadius.circular(17),
        child: InkWell(
          onTap: () {
            Navigator.pop(sheetContext);
            onTap();
          },
          borderRadius: BorderRadius.circular(17),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 13, vertical: 12),
            child: Row(children: [
              Container(
                width: 44,
                height: 44,
                decoration: BoxDecoration(
                  color: mint.withOpacity(.15),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Icon(icon, color: mint, size: 22),
              ),
              const SizedBox(width: 12),
              Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text(title, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w800)),
                const SizedBox(height: 3),
                Text(subtitle, style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 11)),
              ])),
              const Icon(Icons.arrow_forward_ios_rounded, color: mint, size: 15),
            ]),
          ),
        ),
      );

  @override
  Widget build(BuildContext context) {
    return ParentPortal(
      navigatorKey: _parentNavigatorKey,
      builder: (_) => _buildDashboard(),
    );
  }

  Widget _buildDashboard() {
    return Scaffold(
      backgroundColor: Colors.transparent,
      body: VideoBackground(
        assetPath: 'assets/images/background.mp4',
        overlayOpacity: .18,
        child: Stack(
          children: [
            SafeArea(
              child: LayoutBuilder(
                builder: (context, constraints) {
                  return SingleChildScrollView(
                    physics: const BouncingScrollPhysics(),
                    padding: const EdgeInsets.fromLTRB(22, 18, 22, 124),
                    child: Center(
                        child: ConstrainedBox(
                        constraints: BoxConstraints(
                          maxWidth: ResponsiveShell.isWebPreview(context)
                              ? 1120
                              : 600,
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            _buildTopBar(),

                            const SizedBox(height: 26),

                            if (_children.length > 1) ...[
                              ChildSwitcher(
                                children: _children,
                                selectedId: int.tryParse('${_children.first['id']}'),
                                onChanged: _switchChild,
                                dark: true,
                              ),
                              const SizedBox(height: 14),
                            ],

                            _buildChildCard(),

                            if (_feeReminder != null) ...[
                              const SizedBox(height: 16),
                              _buildFeeReminder(),
                            ],

                            const SizedBox(height: 30),

                            _sectionTitle(
                              'Guardian Services',
                              'Stay connected to your child’s hostel life',
                              actions: [
                                _dashboardAction(
                                  icon: Icons.mic_none_rounded,
                                  tooltip: 'Ask or give a command by voice',
                                  // Round 18: the voice assistant has its own panel.
                                  // It uses the same assistant as the chatbot (same
                                  // answers and confirm-first actions) but never
                                  // opens the chatbot screen.
                                  onTap: _startVoiceCommandPanel,
                                ),
                                const SizedBox(width: 8),
                                _dashboardAction(
                                  icon: Icons.smart_toy_outlined,
                                  tooltip: 'Ask about your child',
                                  onTap: () =>
                                      _openScreen(const ChatbotScreen()),
                                ),
                              ],
                            ),

                            const SizedBox(height: 14),

                            _buildServicesGrid(),
                          ],
                        ),
                      ),
                    ),
                  );
                },
              ),
            ),
            _buildBottomNavigation(),
          ],
        ),
      ),
    );
  }

  // =========================================================
  // TOP BAR
  // =========================================================

  Widget _buildTopBar() {
    return SizedBox(
      height: 48,
      width: double.infinity,
      child: Stack(
        alignment: Alignment.center,
        children: [
          Align(
            alignment: Alignment.centerLeft,
            child: Container(
              width: 48,
              height: 48,
              clipBehavior: Clip.antiAlias,
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(14),
                border: Border.all(color: mint.withOpacity(.75)),
                boxShadow: [
                  BoxShadow(
                    color: Colors.black.withOpacity(.18),
                    blurRadius: 10,
                    offset: const Offset(0, 4),
                  ),
                ],
              ),
              child: Transform.scale(
                scale: .82,
                child: Image.asset(
                  'assets/images/logo.png',
                  fit: BoxFit.contain,
                  semanticLabel: 'StayBuddy logo',
                ),
              ),
            ),
          ),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
            decoration: BoxDecoration(
              color: Colors.black.withOpacity(.28),
              borderRadius: BorderRadius.circular(22),
              border: Border.all(color: Colors.white.withOpacity(.18)),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(
                  Icons.verified_user_rounded,
                  size: 14,
                  color: mint,
                ),
                const SizedBox(width: 6),
                Text(
                  'Guardian Portal',
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 11,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ],
            ),
          ),
          Align(
            alignment: Alignment.centerRight,
            child: _circleButton(
              icon: Icons.person_outline_rounded,
              onTap: () => _openScreen(const ParentProfileScreen()),
            ),
          ),
        ],
      ),
    );
  }

  // ignore: unused_element
  Future<void> _startVoiceCommand() async {
    final speech = speech_to_text.SpeechToText();
    final tts = FlutterTts();
    String transcript = '';
    bool handled = false;

    Widget? screenRequested(String value) {
      final text = value.toLowerCase();
      if (RegExp(r'(live location|open location|location open)').hasMatch(text)) return const ParentLocationScreen();
      if (RegExp(r'(attendance|attendence).*(open|show)|open (the )?(attendance|attendence)').hasMatch(text)) return const ParentAttendanceScreen();
      if (RegExp(r'(rent|fees).*(open|show)|open (the )?(rent|fees)').hasMatch(text)) return const ParentFeesScreen();
      if (RegExp(r'(child details).*(open|show)|open (the )?child details').hasMatch(text)) return const ParentChildDetailsScreen();
      if (RegExp(r'(announcements|hostel notices).*(open|show)|open (the )?(announcements|hostel notices)').hasMatch(text)) return const ParentAnnouncementsScreen();
      if (RegExp(r'(emergency alerts).*(open|show)|open (the )?emergency alerts').hasMatch(text)) return const ParentEmergencyScreen();
      if (RegExp(r'(chat with (the )?warden).*(open|show)|open (the )?chat with (the )?warden').hasMatch(text)) return const ParentWardenChatScreen();
      if (RegExp(r'(chat with (my )?child).*(open|show)|open (the )?chat with (my )?child').hasMatch(text)) return const ParentChildChatScreen();
      if (RegExp(r'(notifications).*(open|show)|open (the )?notifications').hasMatch(text)) return const ParentNotificationsScreen();
      if (RegExp(r'(profile).*(open|show)|open (the )?profile').hasMatch(text)) return const ParentProfileScreen();
      return null;
    }

    final available = await speech.initialize();
    if (!mounted) return;
    if (!available) {
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Allow microphone access to use voice commands.')));
      return;
    }

    ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Listening… say “Open attendance” or “Open live location.”')));
    await speech.listen(
      localeId: 'en_US',
      listenFor: const Duration(seconds: 8),
      pauseFor: const Duration(seconds: 2),
      onResult: (result) async {
        transcript = result.recognizedWords;
        if (!result.finalResult || handled || transcript.trim().isEmpty) return;
        handled = true;
        await speech.stop();
        final destination = screenRequested(transcript);
        if (!mounted) return;
        if (destination != null) {
          _openScreen(destination);
        } else {
          ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('I didn’t recognise that screen. Try “Open attendance” or “Open rent.”')));
          await tts.setLanguage('en-US');
          await tts.speak('I didn’t recognise that screen. Please say open attendance, open rent, or open live location.');
        }
      },
    );
  }

  Future<void> _startVoiceCommandPanel() async {
    final speech = speech_to_text.SpeechToText();
    final tts = FlutterTts();
    String transcript = '';
    String answer = '';
    String speechNotice = '';
    bool listening = false;
    bool loadingAnswer = false;
    bool commandSubmitted = false;
    bool speaking = false;
    bool autoListenStarted = false;
    List<Map<String, dynamic>> voiceActions = [];
    StateSetter? updateSheet;
    // Round 20: the parent picks English or Urdu; listening, the reply and the spoken
    // answer all use that language.
    String voiceLang = 'en';

    Widget? screenRequested(String value) {
      final text = value.toLowerCase();
      if (RegExp(r'(live location|location (open|open karo)|open location)').hasMatch(text)) {
        return const ParentLocationScreen();
      }
      if (RegExp(r'(attendance.*(open|open karo)|open attendance)').hasMatch(text)) {
        return const ParentAttendanceScreen();
      }
      if (RegExp(r'((rent|fees).*(open|open karo)|open (rent|fees))').hasMatch(text)) {
        return const ParentFeesScreen();
      }
      if (RegExp(r'(child details.*(open|open karo)|open child details)').hasMatch(text)) {
        return const ParentChildDetailsScreen();
      }
      if (RegExp(r'(announcements.*(open|open karo)|open announcements)').hasMatch(text)) {
        return const ParentAnnouncementsScreen();
      }
      if (RegExp(r'(emergency alerts.*(open|open karo)|open emergency alerts)').hasMatch(text)) {
        return const ParentEmergencyScreen();
      }
      if (RegExp(r'(chat with warden.*(open|open karo)|open chat with warden)').hasMatch(text)) {
        return const ParentWardenChatScreen();
      }
      if (RegExp(r'(chat with child.*(open|open karo)|open chat with child)').hasMatch(text)) {
        return const ParentChildChatScreen();
      }
      return null;
    }

    Future<void> speakAnswer() async {
      if (answer.isEmpty) return;
      try {
        await tts.stop();
        await tts.awaitSpeakCompletion(true);
        final urdu = RegExp(r'[\u0600-\u06FF]').hasMatch(answer);
        await tts.setLanguage(urdu ? 'ur-PK' : 'en-US');
        await tts.setSpeechRate(.46);
        if (updateSheet != null) updateSheet!(() => speaking = true);
        final result = await tts.speak(answer);
        if (result == 0 && updateSheet != null) {
          updateSheet!(() {
            speaking = false;
            speechNotice = 'Speech is unavailable on this device.';
          });
        }
      } catch (_) {
        if (updateSheet != null) {
          updateSheet!(() {
            speaking = false;
            speechNotice = 'Could not play audio. Check your device sound settings.';
          });
        }
      }
    }

    Future<void> submitTranscript() async {
      final spokenText = transcript.trim();
      if (spokenText.isEmpty || updateSheet == null || commandSubmitted) return;
      commandSubmitted = true;
      final requestedScreen = screenRequested(spokenText);
      if (requestedScreen != null) {
        updateSheet!(() {
          listening = false;
          loadingAnswer = false;
        });
        await speech.stop();
        if (context.mounted) {
          Navigator.of(context).pop();
          _openScreen(requestedScreen);
        }
        return;
      }
      updateSheet!(() {
        listening = false;
        loadingAnswer = true;
        answer = '';
        speechNotice = '';
      });
      try {
        // Same assistant as the chatbot, in a private "Voice assistant" chat.
        _voiceSessionId ??= (Map<String, dynamic>.from(
                (await Api().createChatSession(title: 'Voice assistant'))['session'] as Map? ?? const {}))['id']
            ?.toString();
        final result = await Api().sendChatMessage(sessionId: _voiceSessionId!, message: spokenText, language: voiceLang);
        final assistant = Map<String, dynamic>.from(result['assistant_message'] as Map? ?? const {});
        final meta = result['metadata'] is Map
            ? Map<String, dynamic>.from(result['metadata'] as Map)
            : assistant['metadata'] is Map ? Map<String, dynamic>.from(assistant['metadata'] as Map) : <String, dynamic>{};
        final actions = (meta['actions'] ?? result['actions']) as List? ?? const [];
        if (updateSheet != null) {
          updateSheet!(() {
            answer = _plainAnswer(assistant['content']?.toString() ?? 'I could not find an answer for that question.');
            voiceActions = actions
                .whereType<Map>()
                .map((a) => Map<String, dynamic>.from(a))
                .where((a) => a['type'] == 'api' || a['type'] == 'call' || _parentScreenFor(a['target']?.toString()) != null)
                .take(4)
                .toList();
            loadingAnswer = false;
          });
          if (answer.isNotEmpty) await speakAnswer();
        }
      } catch (error) {
        if (updateSheet != null) {
          updateSheet!(() {
            answer = 'I could not answer that right now. Please try again.';
            loadingAnswer = false;
          });
        }
      }
    }

    Future<void> runVoiceAction(BuildContext sheetContext, Map<String, dynamic> action) async {
      // Round 20: "call my child / the warden" by voice opens the phone dialer.
      if (action['type'] == 'call') {
        final phone = (action['phone'] ?? '').toString().replaceAll(RegExp(r'[^0-9+]'), '');
        if (phone.isNotEmpty) await launchUrl(Uri.parse('tel:$phone'));
        return;
      }
      if (action['type'] != 'api') {
        final screen = _parentScreenFor(action['target']?.toString());
        if (screen == null) return;
        Navigator.of(sheetContext).pop();
        _openScreen(screen);
        return;
      }
      final body = action['body'] is Map ? Map<String, dynamic>.from(action['body'] as Map) : <String, dynamic>{};
      final prefill = action['prefill'] is Map ? Map<String, dynamic>.from(action['prefill'] as Map) : const <String, dynamic>{};
      for (final field in List<String>.from(action['required_fields'] as List? ?? const [])) {
        final controller = TextEditingController(text: prefill[field]?.toString() ?? '');
        final value = await showDialog<String>(
          context: sheetContext,
          builder: (dialogContext) => AlertDialog(
            title: Text('Enter ${field.replaceAll('_', ' ')}'),
            content: TextField(controller: controller, autofocus: true, maxLines: 3,
                style: const TextStyle(color: Colors.black87)),
            actionsAlignment: MainAxisAlignment.spaceBetween,
            actions: [
              TextButton(onPressed: () => Navigator.pop(dialogContext), child: const Text('Cancel')),
              FilledButton(onPressed: () => Navigator.pop(dialogContext, controller.text.trim()), child: const Text('Continue')),
            ],
          ),
        );
        if (value == null || value.isEmpty) return;
        body[field] = value;
      }
      final label = action['label']?.toString() ?? 'do this';
      final confirmed = await showDialog<bool>(
        context: sheetContext,
        builder: (dialogContext) => AlertDialog(
          title: const Text('Please confirm'),
          content: Text('Do you want me to ${label.isEmpty ? label : label[0].toLowerCase() + label.substring(1)}?'),
          actionsAlignment: MainAxisAlignment.spaceBetween,
          actions: [
            TextButton(onPressed: () => Navigator.pop(dialogContext, false), child: const Text('Cancel')),
            FilledButton(onPressed: () => Navigator.pop(dialogContext, true), child: const Text('Confirm')),
          ],
        ),
      );
      if (confirmed != true) return;
      try {
        await Api().executeAssistantAction({...action, 'body': body});
        if (updateSheet != null) {
          updateSheet!(() {
            answer = action['success_message']?.toString() ?? 'Done.';
            voiceActions = [];
          });
          await speakAnswer();
        }
      } catch (error) {
        if (updateSheet != null) {
          updateSheet!(() => answer = 'That could not be done: ${error.toString().replaceFirst('Exception: ', '')}');
        }
      }
    }

    final available = await speech.initialize(
      onStatus: (status) {
        if (status != 'done' && status != 'notListening') return;
        if (updateSheet == null) return;
        updateSheet!(() => listening = false);
        if (transcript.trim().isNotEmpty) submitTranscript();
      },
      onError: (error) {
        if (updateSheet == null) return;
        updateSheet!(() {
          listening = false;
          loadingAnswer = false;
          answer = 'Your speech could not be recognised. Check microphone permission and try again.';
        });
      },
    );
    if (!mounted) return;
    if (!available) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            'Microphone or speech recognition is unavailable. Please allow microphone access and try again.',
            style: GoogleFonts.dmSans(),
          ),
          behavior: SnackBarBehavior.floating,
          backgroundColor: darkTeal,
        ),
      );
      return;
    }

    Future<void> beginListening() async {
      if (updateSheet == null) return;
      updateSheet!(() {
        listening = true;
        transcript = '';
        voiceActions = [];
        answer = '';
        speechNotice = '';
        commandSubmitted = false;
      });
      try {
        await speech.listen(
          localeId: voiceLang == 'ur' ? 'ur_PK' : 'en_US',
          listenFor: const Duration(seconds: 20),
          pauseFor: const Duration(seconds: 3),
          onResult: (result) {
            if (updateSheet == null) return;
            updateSheet!(() {
              transcript = result.recognizedWords;
              listening = !result.finalResult;
            });
            if (result.finalResult) submitTranscript();
          },
          onSoundLevelChange: (_) {},
        );
      } catch (_) {
        if (updateSheet == null) return;
        updateSheet!(() {
          listening = false;
          answer = 'Speech recognition is unavailable in this browser. Please check microphone permission and try again.';
        });
      }
    }

    await showModalBottomSheet<void>(
      context: context,
      backgroundColor: Colors.transparent,
      isScrollControlled: true,
      builder: (sheetContext) => StatefulBuilder(
        builder: (context, setSheetState) {
          updateSheet = setSheetState;
          if (!autoListenStarted) {
            autoListenStarted = true;
            WidgetsBinding.instance.addPostFrameCallback((_) {
              if (sheetContext.mounted) beginListening();
            });
          }
          return SafeArea(
            child: Container(
              margin: const EdgeInsets.all(12),
              padding: const EdgeInsets.fromLTRB(20, 14, 20, 24),
              decoration: BoxDecoration(
                color: const Color(0xFF063E40),
                borderRadius: BorderRadius.circular(28),
                border: Border.all(color: mint.withOpacity(.22)),
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Center(
                    child: Container(
                      width: 42,
                      height: 4,
                      decoration: BoxDecoration(
                        color: Colors.white24,
                        borderRadius: BorderRadius.circular(20),
                      ),
                    ),
                  ),
                  const SizedBox(height: 18),
                  SizedBox(
                    height: 52,
                    child: Stack(
                      alignment: Alignment.center,
                      children: [
                      Align(
                        alignment: Alignment.centerLeft,
                        child: Container(
                        width: 42,
                        height: 42,
                        decoration: BoxDecoration(
                          color: teal.withOpacity(.20),
                          borderRadius: BorderRadius.circular(14),
                        ),
                        child: Icon(
                          listening ? Icons.graphic_eq_rounded : Icons.mic_none_rounded,
                          color: mint,
                        ),
                      ),
                      ),
                      Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 96),
                        child: Center(
                          child: Text(
                            'Ask about your child',
                            textAlign: TextAlign.center,
                            maxLines: 2,
                            style: GoogleFonts.dmSans(
                              color: Colors.white,
                              fontSize: 18,
                              fontWeight: FontWeight.w800,
                            ),
                          ),
                        ),
                      ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 12),
                  Center(
                    child: SegmentedButton<String>(
                      segments: const [
                        ButtonSegment(value: 'en', label: Text('English')),
                        ButtonSegment(value: 'ur', label: Text('اردو')),
                      ],
                      selected: {voiceLang},
                      showSelectedIcon: false,
                      style: ButtonStyle(
                        foregroundColor: WidgetStateProperty.resolveWith((states) => states.contains(WidgetState.selected) ? darkTeal : Colors.white),
                        backgroundColor: WidgetStateProperty.resolveWith((states) => states.contains(WidgetState.selected) ? mint : Colors.transparent),
                        side: WidgetStatePropertyAll(BorderSide(color: mint.withOpacity(.6))),
                      ),
                      onSelectionChanged: (value) async {
                        await speech.stop();
                        setSheetState(() {
                          voiceLang = value.first;
                          listening = false;
                          transcript = '';
                          answer = '';
                          voiceActions = [];
                        });
                      },
                    ),
                  ),
                  const SizedBox(height: 18),
                  Center(
                    child: InkWell(
                      onTap: listening
                          ? () async {
                              await speech.stop();
                              if (transcript.trim().isNotEmpty) submitTranscript();
                            }
                          : beginListening,
                      borderRadius: BorderRadius.circular(42),
                      child: Container(
                        width: 72,
                        height: 72,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: listening ? red : teal,
                          border: Border.all(color: mint.withOpacity(.65), width: 2),
                        ),
                        child: Icon(
                          listening ? Icons.stop_rounded : Icons.mic_rounded,
                          color: Colors.white,
                          size: 32,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(height: 14),
                  Center(
                    child: Text(
                      listening
                          ? 'Listening… tap to stop'
                          : (speaking ? 'Speaking answer…' : 'Ready to listen'),
                      style: GoogleFonts.dmSans(
                        color: mint,
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  if (transcript.isNotEmpty) ...[
                    const SizedBox(height: 18),
                    Align(
                      alignment: Alignment.centerLeft,
                      child: Text(
                        'You said',
                        style: GoogleFonts.dmSans(
                          color: Colors.white60,
                          fontSize: 11,
                        ),
                      ),
                    ),
                    const SizedBox(height: 5),
                    Align(
                      alignment: RegExp(r'[\u0600-\u06FF]').hasMatch(transcript)
                          ? Alignment.centerRight
                          : Alignment.centerLeft,
                      child: Text(
                        transcript,
                        textDirection: RegExp(r'[\u0600-\u06FF]').hasMatch(transcript)
                            ? TextDirection.rtl
                            : TextDirection.ltr,
                        textAlign: RegExp(r'[\u0600-\u06FF]').hasMatch(transcript)
                            ? TextAlign.right
                            : TextAlign.left,
                        style: GoogleFonts.dmSans(
                          color: Colors.white,
                          fontSize: 13,
                          height: 1.35,
                        ),
                      ),
                    ),
                  ],
                  if (loadingAnswer) ...[
                    const SizedBox(height: 18),
                    const Center(child: CircularProgressIndicator(color: mint)),
                  ],
                  if (answer.isNotEmpty) ...[
                    const SizedBox(height: 18),
                    Container(
                      width: double.infinity,
                      padding: const EdgeInsets.all(14),
                      decoration: BoxDecoration(
                        color: Colors.black.withOpacity(.24),
                        borderRadius: BorderRadius.circular(16),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Text(
                            answer,
                            textDirection: RegExp(r'[\u0600-\u06FF]').hasMatch(answer)
                                ? TextDirection.rtl
                                : TextDirection.ltr,
                            textAlign: RegExp(r'[\u0600-\u06FF]').hasMatch(answer)
                                ? TextAlign.right
                                : TextAlign.left,
                            style: GoogleFonts.dmSans(
                              color: Colors.white,
                              fontSize: 12,
                              height: 1.45,
                            ),
                          ),
                          Align(
                            alignment: Alignment.centerRight,
                            child: IconButton(
                              tooltip: 'Listen to answer',
                              onPressed: speakAnswer,
                              icon: const Icon(
                                Icons.volume_up_rounded,
                                color: mint,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                  if (voiceActions.isNotEmpty) ...[
                    const SizedBox(height: 12),
                    Wrap(
                      alignment: WrapAlignment.center,
                      spacing: 8,
                      runSpacing: 8,
                      children: [
                        for (final action in voiceActions)
                          FilledButton.icon(
                            style: FilledButton.styleFrom(
                              backgroundColor: action['type'] == 'api' ? mint : action['type'] == 'call' ? teal : Colors.white.withOpacity(.14),
                              foregroundColor: action['type'] == 'api' ? darkTeal : Colors.white,
                            ),
                            onPressed: () => runVoiceAction(context, action),
                            icon: Icon(action['type'] == 'api' ? Icons.check_circle_outline_rounded : action['type'] == 'call' ? Icons.call_rounded : Icons.open_in_new_rounded, size: 16),
                            label: Text(action['label']?.toString() ?? 'Open', style: GoogleFonts.dmSans(fontSize: 12, fontWeight: FontWeight.w700)),
                          ),
                      ],
                    ),
                  ],
                  if (speechNotice.isNotEmpty) ...[
                    const SizedBox(height: 8),
                    Text(speechNotice, textAlign: TextAlign.center,
                      style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 11)),
                  ],
                ],
              ),
            ),
          );
        },
      ),
    );
    await speech.stop();
    await tts.stop();
  }

  Widget _dashboardAction({
    required IconData icon,
    required String tooltip,
    required VoidCallback onTap,
  }) {
    return Tooltip(
      message: tooltip,
      child: Material(
        color: Colors.transparent,
        child: InkWell(
          onTap: onTap,
          borderRadius: BorderRadius.circular(18),
          child: Container(
            width: 37,
            height: 37,
            decoration: BoxDecoration(
              color: teal.withOpacity(.26),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: mint.withOpacity(.30)),
            ),
            child: Icon(icon, color: mint, size: 20),
          ),
        ),
      ),
    );
  }

  Widget _circleButton({required IconData icon, required VoidCallback onTap}) {
    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(50),
        child: Container(
          width: 44,
          height: 44,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: Colors.black.withOpacity(.26),
            border: Border.all(color: Colors.white.withOpacity(.16)),
          ),
          child: Icon(icon, color: Colors.white, size: 22),
        ),
      ),
    );
  }

  // =========================================================
  // CHILD CARD
  // =========================================================

  Widget _buildChildCard() {
    final attendanceLabel = !_hasAttendanceScan
        ? 'No attendance scan today'
        : _isInsideHostel
        ? 'Currently inside hostel'
        : 'Currently outside hostel';
    final attendanceBadge = !_hasAttendanceScan
        ? 'NO SCAN'
        : _isInsideHostel
        ? 'IN'
        : 'OUT';
    final attendanceColor = !_hasAttendanceScan
        ? Colors.white70
        : _isInsideHostel
        ? green
        : Colors.orangeAccent;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [
            const Color(0xFF00645E).withOpacity(.95),
            const Color(0xFF003C3C).withOpacity(.95),
          ],
        ),
        borderRadius: BorderRadius.circular(28),
        border: Border.all(color: mint.withOpacity(.22)),
        boxShadow: [
          BoxShadow(
            color: teal.withOpacity(.12),
            blurRadius: 26,
            spreadRadius: 2,
          ),
        ],
      ),
      child: Column(
        children: [
          Row(
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              Container(
                width: 74,
                height: 74,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: Colors.white.withOpacity(.10),
                  border: Border.all(color: mint, width: 1.5),
                ),
                child: const Icon(
                  Icons.person_rounded,
                  color: Colors.white,
                  size: 45,
                ),
              ),

              const SizedBox(width: 14),

              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      _childName,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white,
                        fontSize: 22,
                        fontWeight: FontWeight.w800,
                      ),
                    ),

                    const SizedBox(height: 4),

                    Text(
                      _programme,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white70,
                        fontSize: 12,
                      ),
                    ),

                    const SizedBox(height: 3),

                    Text(
                      _university,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: mint,
                        fontSize: 12,
                        fontWeight: FontWeight.w600,
                      ),
                    ),

                    const SizedBox(height: 8),

                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      children: [
                        _smallInfoChip(Icons.meeting_room_outlined, _roomLabel),
                        _smallInfoChip(Icons.bed_outlined, _bedLabel),
                      ],
                    ),
                  ],
                ),
              ),
            ],
          ),

          const SizedBox(height: 18),

          Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 11),
            decoration: BoxDecoration(
              color: Colors.black.withOpacity(.12),
              borderRadius: BorderRadius.circular(16),
            ),
            child: Row(
              children: [
                Container(
                  width: 9,
                  height: 9,
                  decoration: BoxDecoration(
                    color: attendanceColor,
                    shape: BoxShape.circle,
                  ),
                ),

                const SizedBox(width: 8),

                Expanded(
                  child: Text(
                    attendanceLabel,
                    overflow: TextOverflow.ellipsis,
                    style: GoogleFonts.dmSans(
                      color: Colors.white,
                      fontWeight: FontWeight.w600,
                      fontSize: 12,
                    ),
                  ),
                ),

                Text(
                  attendanceBadge,
                  style: GoogleFonts.dmSans(
                    color: attendanceColor,
                    fontWeight: FontWeight.w800,
                    fontSize: 12,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _smallInfoChip(IconData icon, String text) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
      decoration: BoxDecoration(
        color: Colors.white.withOpacity(.07),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, color: mint, size: 15),
          const SizedBox(width: 5),
          Text(
            text,
            style: GoogleFonts.dmSans(
              color: Colors.white70,
              fontSize: 11,
              fontWeight: FontWeight.w600,
            ),
          ),
        ],
      ),
    );
  }

  // =========================================================
  // SECTION TITLE
  // =========================================================

  Widget _sectionTitle(String title, String subtitle, {List<Widget> actions = const []}) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.center,
      children: [
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                title,
                style: GoogleFonts.dmSans(
                  color: Colors.white,
                  fontSize: 18,
                  fontWeight: FontWeight.w800,
                ),
              ),
              if (subtitle.isNotEmpty) ...[
                const SizedBox(height: 2),
                Text(
                  subtitle,
                  style: GoogleFonts.dmSans(color: Colors.white38, fontSize: 11),
                ),
              ],
            ],
          ),
        ),
        if (actions.isNotEmpty) ...actions,
      ],
    );
  }

  // =========================================================
  // SERVICES GRID
  // =========================================================

  Widget _buildServicesGrid() {
    final services = [
      _ParentService(
        title: 'Child Details',
        subtitle: 'Profile and accommodation',
        icon: Icons.badge_outlined,
        onTap: () {
          _openScreen(const ParentChildDetailsScreen());
        },
      ),

      _ParentService(
        title: 'Rent',
        subtitle: 'Bills and payment history',
        icon: Icons.account_balance_wallet_outlined,
        onTap: () {
          _openScreen(const ParentFeesScreen());
        },
      ),

      _ParentService(
        title: 'Attendance',
        subtitle: 'Entry and exit records',
        icon: Icons.fact_check_outlined,
        onTap: () {
          _openScreen(const ParentAttendanceScreen());
        },
      ),

      _ParentService(
        title: 'Live Location',
        subtitle: 'See the shared location',
        icon: Icons.location_on_outlined,
        onTap: () {
          _openScreen(const ParentLocationScreen());
        },
      ),

      _ParentService(
        title: 'Chat',
        subtitle: 'Message your child or warden',
        icon: Icons.forum_rounded,
        onTap: _openChatChooser,
      ),

      _ParentService(
        title: 'Hostel Notices',
        subtitle: 'Updates from the hostel',
        icon: Icons.campaign_outlined,
        onTap: () {
          _openScreen(const ParentAnnouncementsScreen());
        },
      ),

      _ParentService(
        title: 'Emergency Alerts',
        subtitle: 'Contact the warden quickly',
        icon: Icons.emergency_outlined,
        danger: true,
        onTap: () {
          _openScreen(const ParentEmergencyScreen());
        },
      ),
    ];

    return LayoutBuilder(
      builder: (context, constraints) {
        final isWeb = ResponsiveShell.isWebPreview(context);
        final bool narrow = constraints.maxWidth < 370;

        return GridView.builder(
          shrinkWrap: true,
          physics: const NeverScrollableScrollPhysics(),
          itemCount: services.length,
          gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
            crossAxisCount: isWeb ? 4 : (narrow ? 1 : 2),
            crossAxisSpacing: 15,
            mainAxisSpacing: 15,
            // Give every card enough vertical room for two-line labels on
            // compact phone widths. This prevents a RenderFlex overflow.
            childAspectRatio: isWeb ? 1.85 : (narrow ? 3.25 : 1.55),
          ),
          itemBuilder: (_, index) {
            return _serviceCard(services[index]);
          },
        );
      },
    );
  }

  Widget _serviceCard(_ParentService service) {
    final Color iconColor = service.danger ? Colors.redAccent : mint;

    final Color cardBorder = service.danger
        ? Colors.redAccent.withOpacity(.30)
        : mint.withOpacity(.13);

    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: service.onTap,
        borderRadius: BorderRadius.circular(22),
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 13),
          decoration: BoxDecoration(
            gradient: LinearGradient(
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
              colors: service.danger
                  ? [
                      const Color(0xFF40282B).withOpacity(.94),
                      const Color(0xFF073F41).withOpacity(.96),
                    ]
                  : [
                      const Color(0xFF07585A).withOpacity(.94),
                      const Color(0xFF033D40).withOpacity(.96),
                    ],
            ),
            borderRadius: BorderRadius.circular(22),
            border: Border.all(color: cardBorder),
            boxShadow: [
              BoxShadow(
                color: Colors.black.withOpacity(.24),
                blurRadius: 16,
                offset: const Offset(0, 7),
              ),
            ],
          ),
          child: Row(
            children: [
              Container(
                width: 46,
                height: 46,
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    colors: service.danger
                        ? [Colors.redAccent.withOpacity(.20), Colors.redAccent.withOpacity(.08)]
                        : [mint.withOpacity(.22), mint.withOpacity(.08)],
                  ),
                  borderRadius: BorderRadius.circular(15),
                ),
                child: Icon(service.icon, color: iconColor, size: 23),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      service.title,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: service.danger ? const Color(0xFFFF9A9A) : Colors.white,
                        fontSize: 13,
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      service.subtitle,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white70,
                        fontSize: 10,
                        height: 1.3,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 6),
              Icon(Icons.arrow_forward_ios_rounded, color: iconColor.withOpacity(.8), size: 13),
            ],
          ),
        ),
      ),
    );
  }

  // =========================================================
  // IMPORTANT CARDS
  // =========================================================

  Widget _buildFeeReminder() {
    final r = _feeReminder!;
    final days = int.tryParse('${r['days_until_due']}') ?? 0;
    final amount = double.tryParse('${r['remaining_amount']}')?.round() ?? 0;
    final when = days < 0 ? 'was due ${-days} day${days == -1 ? '' : 's'} ago' : days == 0 ? 'is due today' : 'is due in $days day${days == 1 ? '' : 's'}';
    final overdue = days < 0;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(15),
      decoration: BoxDecoration(
        color: Colors.white.withOpacity(.08),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: (overdue ? red : mint).withOpacity(.45)),
      ),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [
          Icon(Icons.receipt_long_rounded, color: overdue ? red : mint),
          const SizedBox(width: 10),
          Expanded(
            child: Text(overdue ? 'Rent overdue' : 'Fee due reminder',
                style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 16)),
          ),
        ]),
        const SizedBox(height: 6),
        Text(
          '${r['title'] ?? 'Hostel fee'} for ${r['student_name'] ?? _childName}: PKR $amount $when (${r['hostel_name'] ?? ''}).',
          style: GoogleFonts.dmSans(color: Colors.white70, fontSize: 13, height: 1.4),
        ),
        const SizedBox(height: 8),
        Row(children: [
          TextButton(
            onPressed: _snoozeFeeReminder,
            style: TextButton.styleFrom(foregroundColor: Colors.white70),
            child: const Text('Remind me later'),
          ),
          const Spacer(),
          FilledButton(
            onPressed: () => _openScreen(const ParentFeesScreen()),
            style: FilledButton.styleFrom(backgroundColor: overdue ? red : teal),
            child: const Text('View rent'),
          ),
        ]),
      ]),
    );
  }

  Widget _buildAttendanceUpdate() {
    return _infoCard(
      icon: Icons.login_rounded,
      iconColor: green,
      title: '$_childName hostel update',
      description: 'Today at 7:45 AM',
      trailing: 'IN',
      trailingColor: green,
      onTap: () {
        _openScreen(const ParentAttendanceScreen());
      },
    );
  }

  Widget _buildAnnouncement() {
    return _infoCard(
      icon: Icons.campaign_outlined,
      iconColor: const Color(0xFFFFD166),
      title: 'Hostel Announcement',
      description: 'Mess timing has been updated.',
      trailing: 'Read',
      onTap: () {
        _openScreen(const ParentAnnouncementsScreen());
      },
    );
  }

  Widget _infoCard({
    required IconData icon,
    required Color iconColor,
    required String title,
    required String description,
    required String trailing,
    required VoidCallback onTap,
    Color trailingColor = mint,
  }) {
    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(20),
        child: Container(
          width: double.infinity,
          padding: const EdgeInsets.all(15),
          decoration: BoxDecoration(
            color: Colors.black.withOpacity(.32),
            borderRadius: BorderRadius.circular(20),
            border: Border.all(color: Colors.white.withOpacity(.08)),
          ),
          child: Row(
            children: [
              Container(
                width: 45,
                height: 45,
                decoration: BoxDecoration(
                  color: iconColor.withOpacity(.12),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Icon(icon, color: iconColor, size: 22),
              ),

              const SizedBox(width: 12),

              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      title,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white,
                        fontSize: 13,
                        fontWeight: FontWeight.w700,
                      ),
                    ),

                    const SizedBox(height: 3),

                    Text(
                      description,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white.withOpacity(0.45),
                        fontSize: 11,
                        height: 1.3,
                      ),
                    ),
                  ],
                ),
              ),

              const SizedBox(width: 8),

              Text(
                trailing,
                style: GoogleFonts.dmSans(
                  color: trailingColor,
                  fontSize: 11,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  // =========================================================
  // BOTTOM NAVIGATION
  // =========================================================

  Widget _buildBottomNavigation() {
    return Positioned(
      left: 16,
      right: 16,
      bottom: 14,
      child: SafeArea(
        top: false,
        // Round 18: centred and narrower, matching the centred layout.
        child: Center(
        child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 440),
        child: Container(
          height: 68,
          padding: const EdgeInsets.symmetric(horizontal: 12),
          decoration: BoxDecoration(
            color: Colors.black.withOpacity(.72),
            borderRadius: BorderRadius.circular(24),
            border: Border.all(color: Colors.white.withOpacity(.18)),
            boxShadow: [
              BoxShadow(
                color: Colors.black.withOpacity(.35),
                blurRadius: 18,
                offset: const Offset(0, 8),
              ),
            ],
          ),
          child: Row(
            children: [
              _navItem(
                icon: Icons.home_rounded,
                label: 'Home',
                active: true,
                onTap: () {},
              ),

              _navItem(
                icon: _unread > 0 ? Icons.notifications_active_rounded : Icons.notifications_none_rounded,
                label: _unread > 0 ? 'Notifications ($_unread)' : 'Notifications',
                active: _unread > 0,
                onTap: () {
                  _openScreen(const ParentNotificationsScreen());
                  Future.delayed(const Duration(seconds: 2), _loadUnread);
                },
              ),

              _navItem(
                icon: Icons.person_outline_rounded,
                label: 'Profile',
                onTap: () {
                  _openScreen(const ParentProfileScreen());
                },
              ),
            ],
          ),
        ),
        ),
        ),
      ),
    );
  }

  Widget _navItem({
    required IconData icon,
    required String label,
    required VoidCallback onTap,
    bool active = false,
  }) {
    return Expanded(
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(18),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Icon(icon, size: 21, color: active ? mint : Colors.white30),

            const SizedBox(height: 4),

            Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: GoogleFonts.dmSans(
                color: active ? mint : Colors.white30,
                fontSize: 9,
                fontWeight: active ? FontWeight.w700 : FontWeight.w500,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _ParentService {
  final String title;
  final String subtitle;
  final IconData icon;
  final VoidCallback onTap;
  final bool danger;

  const _ParentService({
    required this.title,
    required this.subtitle,
    required this.icon,
    required this.onTap,
    this.danger = false,
  });
}
