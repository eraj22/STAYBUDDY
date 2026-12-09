import 'dart:async';

import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:video_player/video_player.dart';
import '../../widgets/static_background.dart';
import '../../api.dart';
import '../../widgets/date_month_slider.dart';

class ParentNotificationsScreen extends StatefulWidget {
  const ParentNotificationsScreen({super.key});

  @override
  State<ParentNotificationsScreen> createState() =>
      _ParentNotificationsScreenState();
}

class _ParentNotificationsScreenState
    extends State<ParentNotificationsScreen> {
  late VideoPlayerController _videoController;

  static const Color background = Color(0xFF063E40);
  static const Color darkTeal = Color(0xFF074F51);
  static const Color teal = Color(0xFF0A6B6E);
  static const Color mint = Color(0xFF5DCAA5);
  static const Color green = Color(0xFF35EE96);
  static const Color red = Color(0xFFFF6B6B);
  static const Color warning = Color(0xFFFFD166);
  static const Color purple = Color(0xFFB7A8FF);

  String _selectedFilter = 'All';
  // Round 18: date slider (whole month or one day).
  DateTime _month = DateTime(DateTime.now().year, DateTime.now().month);
  int? _day = DateTime.now().day;
  Timer? _notificationsRefreshTimer;
  bool _loadingNotifications = false;

  final List<String> _filters = const [
    'All',
    'Attendance',
    'Rent',
    'Penalties',
    'Emergency',
    'General',
  ];

  List<_ParentNotification> _notifications = [];

  @override
  void initState() {
    super.initState();
    _loadNotifications();
    _notificationsRefreshTimer = Timer.periodic(
      const Duration(seconds: 5),
      (_) => _loadNotifications(),
    );

    _videoController = VideoPlayerController.asset(
      'assets/images/background.mp4',
    ); // background video replaced by a static image
  }

  Future<void> _loadNotifications() async {
    if (_loadingNotifications) return;
    _loadingNotifications = true;
    try {
      final rows = await Api().getNotifications();
      // Hostel announcements have their own screen (Hostel Notices), so they
      // are left out of this inbox.
      final notifications = rows.whereType<Map>().where((row) {
        final raw = (row['type'] ?? '').toString().toLowerCase();
        return !raw.contains('announcement');
      }).map((row) {
        final data = Map<String, dynamic>.from(row);
        final type = _displayType(data['type']?.toString());
        return _ParentNotification(
          id: int.tryParse(data['id']?.toString() ?? '') ?? 0,
          title: data['title']?.toString().trim().isNotEmpty == true
              ? data['title'].toString()
              : 'Hostel update',
          subtitle: data['body']?.toString().trim().isNotEmpty == true
              ? data['body'].toString()
              : 'You have a new update from the hostel.',
          time: _formatTime(data['created_at']?.toString()),
          createdAt: DateTime.tryParse(data['created_at']?.toString() ?? '')?.toLocal(),
          type: type,
          icon: _iconFor(type, data['type']?.toString()),
          color: _colorFor(type),
          unread: data['read_at'] == null,
        );
      }).toList();
      // Open rent bills (the same ones the dashboard's "Rent overdue" card
      // shows) are listed under Rent even when no reminder was sent today.
      try {
        final reminders = await Api().parentFeeReminders();
        for (final r in reminders) {
          final days = int.tryParse('${r['days_until_due']}') ?? 0;
          final amount = double.tryParse('${r['remaining_amount']}')?.round() ?? 0;
          final when = days < 0
              ? 'was due ${-days} day${days == -1 ? '' : 's'} ago'
              : days == 0
                  ? 'is due today'
                  : 'is due in $days day${days == 1 ? '' : 's'}';
          notifications.insert(0, _ParentNotification(
            id: 0,
            title: days < 0 ? 'Rent overdue' : 'Rent due',
            subtitle: '${r['title'] ?? 'Monthly hostel rent'} for ${r['student_name'] ?? 'your child'}: PKR $amount $when${(r['hostel_name'] ?? '').toString().isEmpty ? '' : ' (${r['hostel_name']})'}.',
            time: _formatTime(r['due_date']?.toString()),
            type: 'Rent',
            icon: Icons.receipt_long_rounded,
            color: days < 0 ? red : warning,
            unread: false,
          ));
        }
      } catch (_) {}
      if (mounted) setState(() => _notifications = notifications);
    } catch (_) {
      if (mounted) setState(() => _notifications = []);
    } finally {
      _loadingNotifications = false;
    }
  }

  String _displayType(String? rawType) {
    final value = (rawType ?? '').toLowerCase();
    if (value.contains('attendance')) return 'Attendance';
    if (value.contains('penalty')) return 'Penalties';
    if (value.contains('emergency')) return 'Emergency';
    if (value.contains('fee') || value.contains('rent') || value.contains('payment')) return 'Rent';
    return 'General';
  }

  IconData _iconFor(String type, String? rawType) {
    if (type == 'Attendance') {
      return (rawType ?? '').toLowerCase().contains('out')
          ? Icons.logout_rounded
          : Icons.login_rounded;
    }
    if (type == 'Rent') return Icons.payments_outlined;
    if (type == 'Penalties') return Icons.gavel_rounded;
    if (type == 'Emergency') return Icons.emergency_outlined;
    if ((rawType ?? '').toLowerCase().contains('location')) return Icons.location_on_outlined;
    if ((rawType ?? '').toLowerCase().contains('announcement')) return Icons.campaign_outlined;
    return Icons.notifications_outlined;
  }

  Color _colorFor(String type) {
    if (type == 'Attendance') return green;
    if (type == 'Rent') return warning;
    if (type == 'Penalties') return Colors.orangeAccent;
    if (type == 'Emergency') return red;
    return mint;
  }

  String _formatTime(String? value) {
    final date = DateTime.tryParse(value ?? '')?.toLocal();
    if (date == null) return '';
    final today = DateTime.now();
    final day = DateTime(date.year, date.month, date.day);
    final currentDay = DateTime(today.year, today.month, today.day);
    final label = day == currentDay
        ? 'Today'
        : day == currentDay.subtract(const Duration(days: 1))
            ? 'Yesterday'
            : '${date.day.toString().padLeft(2, '0')}/${date.month.toString().padLeft(2, '0')}/${date.year}';
    final hour = date.hour % 12 == 0 ? 12 : date.hour % 12;
    final minute = date.minute.toString().padLeft(2, '0');
    return '$label • $hour:$minute ${date.hour >= 12 ? 'PM' : 'AM'}';
  }

  @override
  void dispose() {
    _notificationsRefreshTimer?.cancel();
    _videoController.dispose();
    super.dispose();
  }

  List<_ParentNotification> get _filteredNotifications {
    // Open rent bills (no date) stay visible whatever date is chosen.
    return _notifications
        .where((item) => item.createdAt == null || DateMonthSlider.matches(item.createdAt, _month, _day))
        .where((item) => _selectedFilter == 'All' || item.type == _selectedFilter)
        .toList();
  }

  Future<void> _markAllRead() async {
    final unread = _notifications.where((item) => item.unread && item.id > 0).toList();
    try {
      await Future.wait(unread.map((item) => Api().markNotificationRead(item.id)));
    } catch (_) {}
    if (!mounted) return;
    setState(() {
      for (final item in _notifications) {
        item.unread = false;
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: background,
      body: Stack(
        children: [
          _buildBackground(),

          Positioned.fill(
            child: Container(
              color: Colors.black.withOpacity(.46),
            ),
          ),

          SafeArea(
            child: Column(
              children: [
                _buildTopBar(),

                Expanded(
                  child: SingleChildScrollView(
                    physics: const BouncingScrollPhysics(),
                    padding: const EdgeInsets.fromLTRB(
                      18,
                      10,
                      18,
                      30,
                    ),
                    child: Center(
                      child: ConstrainedBox(
                        constraints: const BoxConstraints(
                          maxWidth: 900,
                        ),
                        child: Column(
                          crossAxisAlignment:
                              CrossAxisAlignment.start,
                          children: [
                            // Round 18: the date slider replaces the
                            // "You are all caught up" card.
                            DateMonthSlider(
                              month: _month,
                              day: _day,
                              helpText: 'Choose a notification date',
                              markedDays: {
                                for (final n in _notifications)
                                  if (n.createdAt != null && DateMonthSlider.matches(n.createdAt, _month, null)) n.createdAt!.day,
                              },
                              onChanged: (month, day) => setState(() {
                                _month = month;
                                _day = day;
                              }),
                            ),

                            const SizedBox(height: 20),

                            _sectionTitle(
                              'Filter Notifications',
                              'View alerts by category',
                            ),

                            const SizedBox(height: 12),

                            _buildFilters(),

                            const SizedBox(height: 22),

                            _sectionTitle(
                              'Recent Alerts',
                              'Latest updates related to your child',
                            ),

                            const SizedBox(height: 12),

                            if (_filteredNotifications.isEmpty)
                              _buildEmptyState()
                            else
                              ..._filteredNotifications.map(
                                (item) => Padding(
                                  padding:
                                      const EdgeInsets.only(
                                    bottom: 11,
                                  ),
                                  child:
                                      _notificationCard(item),
                                ),
                              ),
                          ],
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildBackground() {
    if (!_videoController.value.isInitialized) {
      return const Positioned.fill(child: AppStaticBackground());
    }

    return Positioned.fill(
      child: FittedBox(
        fit: BoxFit.cover,
        child: SizedBox(
          width: _videoController.value.size.width,
          height:
              _videoController.value.size.height,
          child: VideoPlayer(
            _videoController,
          ),
        ),
      ),
    );
  }

  Widget _buildTopBar() {
    return Padding(
      padding: const EdgeInsets.fromLTRB(
        10,
        8,
        14,
        8,
      ),
      child: Row(
        children: [
          IconButton(
            onPressed: () =>
                Navigator.pop(context),
            icon: const Icon(
              Icons.arrow_back_ios_new_rounded,
              color: Colors.white,
              size: 20,
            ),
          ),

          const SizedBox(width: 4),

          Expanded(
            child: Text(
              'Notifications',
              overflow: TextOverflow.ellipsis,
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontSize: 18,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),

          TextButton(
            onPressed: _markAllRead,
            child: Text(
              'Mark all read',
              style: GoogleFonts.dmSans(
                color: mint,
                fontSize: 11,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
        ],
      ),
    );
  }

  // ignore: unused_element
  Widget _buildSummaryCard() {
    final unreadCount = _notifications
        .where((item) => item.unread)
        .length;

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(19),
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [
            const Color(0xFF00645E)
                .withOpacity(.96),
            const Color(0xFF003B3B)
                .withOpacity(.96),
          ],
        ),
        borderRadius:
            BorderRadius.circular(27),
        border: Border.all(
          color: mint.withOpacity(.20),
        ),
      ),
      child: Row(
        children: [
          Container(
            width: 58,
            height: 58,
            decoration: BoxDecoration(
              color: teal.withOpacity(.14),
              borderRadius:
                  BorderRadius.circular(18),
            ),
            child: const Icon(
              Icons.notifications_active_outlined,
              color: mint,
              size: 29,
            ),
          ),

          const SizedBox(width: 14),

          Expanded(
            child: Column(
              crossAxisAlignment:
                  CrossAxisAlignment.start,
              children: [
                Text(
                  unreadCount == 0
                      ? 'You are all caught up'
                      : '$unreadCount unread notification${unreadCount == 1 ? '' : 's'}',
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 16,
                    fontWeight: FontWeight.w800,
                  ),
                ),

                const SizedBox(height: 4),

                Text(
                  unreadCount == 0
                      ? 'There are no new notifications right now.'
                      : 'Attendance, rent, penalty and emergency updates appear here.',
                  style: GoogleFonts.dmSans(
                    color: Colors.white60,
                    fontSize: 11,
                    height: 1.4,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _sectionTitle(
    String title,
    String subtitle,
  ) {
    return Column(
      crossAxisAlignment:
          CrossAxisAlignment.start,
      children: [
        Text(
          title,
          style: GoogleFonts.dmSans(
            color: Colors.white,
            fontSize: 18,
            fontWeight: FontWeight.w800,
          ),
        ),

        const SizedBox(height: 2),

        Text(
          subtitle,
          style: GoogleFonts.dmSans(
            color: Colors.white38,
            fontSize: 11,
          ),
        ),
      ],
    );
  }

  Widget _buildFilters() {
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      physics: const BouncingScrollPhysics(),
      child: Row(
        children: _filters.map((filter) {
          final selected =
              filter == _selectedFilter;

          return Padding(
            padding:
                const EdgeInsets.only(right: 8),
            child: InkWell(
              onTap: () {
                setState(() {
                  _selectedFilter = filter;
                });
              },
              borderRadius:
                  BorderRadius.circular(30),
              child: AnimatedContainer(
                duration: const Duration(
                  milliseconds: 180,
                ),
                padding:
                    const EdgeInsets.symmetric(
                  horizontal: 14,
                  vertical: 9,
                ),
                decoration: BoxDecoration(
                  color: selected
                      ? teal.withOpacity(.18)
                      : darkTeal.withOpacity(.67),
                  borderRadius:
                      BorderRadius.circular(30),
                  border: Border.all(
                    color: selected
                        ? mint.withOpacity(.45)
                        : mint.withOpacity(.09),
                  ),
                ),
                child: Text(
                  filter,
                  style: GoogleFonts.dmSans(
                    color: selected
                        ? mint
                        : Colors.white54,
                    fontSize: 11,
                    fontWeight: selected
                        ? FontWeight.w700
                        : FontWeight.w500,
                  ),
                ),
              ),
            ),
          );
        }).toList(),
      ),
    );
  }

  Widget _notificationCard(
    _ParentNotification notification,
  ) {
    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: () async {
          if (!notification.unread) return;
          try {
            if (notification.id > 0) await Api().markNotificationRead(notification.id);
            if (mounted) setState(() => notification.unread = false);
          } catch (_) {}
        },
        borderRadius:
            BorderRadius.circular(21),
        child: Container(
          width: double.infinity,
          padding: const EdgeInsets.all(15),
          decoration: BoxDecoration(
            color: notification.unread
                ? const Color(0xFF004848)
                    .withOpacity(.78)
                : darkTeal.withOpacity(.65),
            borderRadius:
                BorderRadius.circular(21),
            border: Border.all(
              color: notification.unread
                  ? notification.color
                      .withOpacity(.20)
                  : mint.withOpacity(.08),
            ),
          ),
          child: Row(
            crossAxisAlignment:
                CrossAxisAlignment.start,
            children: [
              Container(
                width: 46,
                height: 46,
                decoration: BoxDecoration(
                  color: notification.color
                      .withOpacity(.10),
                  borderRadius:
                      BorderRadius.circular(14),
                ),
                child: Icon(
                  notification.icon,
                  color: notification.color,
                  size: 23,
                ),
              ),

              const SizedBox(width: 12),

              Expanded(
                child: Column(
                  crossAxisAlignment:
                      CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        Expanded(
                          child: Text(
                            notification.title,
                            maxLines: 2,
                            overflow:
                                TextOverflow
                                    .ellipsis,
                            style:
                                GoogleFonts.dmSans(
                              color: Colors.white,
                              fontSize: 13,
                              fontWeight:
                                  notification
                                          .unread
                                      ? FontWeight
                                          .w800
                                      : FontWeight
                                          .w600,
                            ),
                          ),
                        ),

                        if (notification.unread)
                          Container(
                            width: 8,
                            height: 8,
                            margin:
                                const EdgeInsets.only(
                              left: 8,
                            ),
                            decoration:
                                BoxDecoration(
                              color:
                                  notification.color,
                              shape: BoxShape.circle,
                            ),
                          ),
                      ],
                    ),

                    const SizedBox(height: 5),

                    Text(
                      notification.subtitle,
                      maxLines: 3,
                      overflow:
                          TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white.withOpacity(0.50),
                        fontSize: 11,
                        height: 1.4,
                      ),
                    ),

                    const SizedBox(height: 9),

                    Row(
                      children: [
                        Container(
                          padding:
                              const EdgeInsets
                                  .symmetric(
                            horizontal: 8,
                            vertical: 4,
                          ),
                          decoration:
                              BoxDecoration(
                            color:
                                notification.color
                                    .withOpacity(
                              .08,
                            ),
                            borderRadius:
                                BorderRadius
                                    .circular(20),
                          ),
                          child: Text(
                            notification.type,
                            style:
                                GoogleFonts.dmSans(
                              color:
                                  notification.color,
                              fontSize: 9,
                              fontWeight:
                                  FontWeight.w700,
                            ),
                          ),
                        ),

                        const SizedBox(width: 8),

                        Expanded(
                          child: Text(
                            notification.time,
                            maxLines: 1,
                            overflow:
                                TextOverflow
                                    .ellipsis,
                            textAlign:
                                TextAlign.end,
                            style:
                                GoogleFonts.dmSans(
                              color:
                                  Colors.white30,
                              fontSize: 9,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildEmptyState() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(
        horizontal: 20,
        vertical: 42,
      ),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(.32),
        borderRadius:
            BorderRadius.circular(22),
        border: Border.all(
          color: mint.withOpacity(.08),
        ),
      ),
      child: Column(
        children: [
          Container(
            width: 58,
            height: 58,
            decoration: BoxDecoration(
              color: teal.withOpacity(.10),
              shape: BoxShape.circle,
            ),
            child: const Icon(
              Icons.notifications_none_rounded,
              color: mint,
              size: 27,
            ),
          ),

          const SizedBox(height: 13),

          Text(
            'No notifications',
            style: GoogleFonts.dmSans(
              color: Colors.white,
              fontSize: 14,
              fontWeight: FontWeight.w700,
            ),
          ),

          const SizedBox(height: 4),

          Text(
            'There are no notifications in this category.',
            textAlign: TextAlign.center,
            style: GoogleFonts.dmSans(
              color: Colors.white38,
              fontSize: 11,
            ),
          ),
        ],
      ),
    );
  }
}

class _ParentNotification {
  final int id;
  final String title;
  final String subtitle;
  final String time;
  final DateTime? createdAt;
  final String type;
  final IconData icon;
  final Color color;
  bool unread;

  _ParentNotification({
    required this.id,
    required this.title,
    required this.subtitle,
    required this.time,
    this.createdAt,
    required this.type,
    required this.icon,
    required this.color,
    required this.unread,
  });
}
