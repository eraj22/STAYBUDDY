import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:video_player/video_player.dart';
import '../../api.dart';

class ParentAnnouncementsScreen extends StatefulWidget {
  const ParentAnnouncementsScreen({super.key});

  @override
  State<ParentAnnouncementsScreen> createState() =>
      _ParentAnnouncementsScreenState();
}

class _ParentAnnouncementsScreenState
    extends State<ParentAnnouncementsScreen> {
  late VideoPlayerController _videoController;

  static const Color background = Color(0xFF063E40);
  static const Color teal = Color(0xFF0A6B6E);
  static const Color mint = Color(0xFF5DCAA5);

  List<Map<String, dynamic>> _announcements = const [];
  int? _studentId;

  @override
  void initState() {
    super.initState();
    _loadAnnouncements();

    _videoController = VideoPlayerController.asset(
      'assets/images/background.mp4',
    )
      ..initialize().then((_) {
        if (!mounted) return;

        _videoController
          ..setLooping(true)
          ..setVolume(0)
          ..play();

        setState(() {});
      });
  }

  Future<void> _loadAnnouncements() async {
    try {
      final children = await Api().getParentChildren();
      if (children.isEmpty || children.first is! Map) return;
      final studentId = int.tryParse((children.first as Map)['id']?.toString() ?? '');
      if (studentId == null) return;
      _studentId = studentId;
      final rows = await Api().getParentChildAnnouncements(studentId);
      if (mounted) setState(() => _announcements = rows.whereType<Map>().map((row) => Map<String, dynamic>.from(row)).toList());
    } catch (_) {
      if (mounted) setState(() => _announcements = const []);
    }
  }

  @override
  void dispose() {
    _videoController.dispose();
    super.dispose();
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
                          maxWidth: 600,
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            _buildHeaderCard(),

                            const SizedBox(height: 20),

                            _sectionTitle(
                              'Latest Announcements',
                              'Updates shared by hostel administration',
                            ),

                            const SizedBox(height: 12),

                            if (_announcements.isNotEmpty) _liveAnnouncementList(),
                            if (_announcements.isEmpty)
                              Text(
                                'No hostel announcements have been posted yet.',
                                style: GoogleFonts.dmSans(
                                  color: Colors.white60,
                                  fontSize: 12,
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
      return const Positioned.fill(
        child: ColoredBox(
          color: background,
        ),
      );
    }

    return Positioned.fill(
      child: FittedBox(
        fit: BoxFit.cover,
        child: SizedBox(
          width: _videoController.value.size.width,
          height: _videoController.value.size.height,
          child: VideoPlayer(_videoController),
        ),
      ),
    );
  }

  Widget _buildTopBar() {
    return Padding(
      padding: const EdgeInsets.fromLTRB(
        10,
        8,
        18,
        8,
      ),
      child: Row(
        children: [
          IconButton(
            onPressed: () => Navigator.pop(context),
            icon: const Icon(
              Icons.arrow_back_ios_new_rounded,
              color: Colors.white,
              size: 20,
            ),
          ),

          const SizedBox(width: 4),

          Expanded(
            child: Text(
              'Announcements',
              overflow: TextOverflow.ellipsis,
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontSize: 18,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),

          Container(
            width: 42,
            height: 42,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: Colors.white.withOpacity(.07),
              border: Border.all(
                color: mint.withOpacity(.14),
              ),
            ),
            child: const Icon(
              Icons.campaign_outlined,
              color: mint,
              size: 21,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildHeaderCard() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [
            const Color(0xFF00645E).withOpacity(.96),
            const Color(0xFF003B3B).withOpacity(.96),
          ],
        ),
        borderRadius: BorderRadius.circular(28),
        border: Border.all(
          color: mint.withOpacity(.20),
        ),
        boxShadow: [
          BoxShadow(
            color: teal.withOpacity(.12),
            blurRadius: 24,
            spreadRadius: 1,
          ),
        ],
      ),
      child: Row(
        children: [
          Container(
            width: 58,
            height: 58,
            decoration: BoxDecoration(
              color: teal.withOpacity(.16),
              borderRadius: BorderRadius.circular(18),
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
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Hostel Updates',
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 18,
                    fontWeight: FontWeight.w800,
                  ),
                ),

                const SizedBox(height: 4),

                Text(
                  'Stay informed about important hostel notices and updates.',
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

  Widget _liveAnnouncementList() => Column(
    children: _announcements.map((item) {
      final created = DateTime.tryParse(
        item['created_at']?.toString() ?? '',
      )?.toLocal();
      final acknowledged = item['acknowledged_at'] != null;
      return Padding(
        padding: const EdgeInsets.only(bottom: 12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.end,
          children: [
            _announcementCard(
              icon: Icons.campaign_outlined,
              iconColor: mint,
              category: 'Hostel update',
              title: item['title']?.toString() ?? 'Hostel announcement',
              description: item['body']?.toString() ?? '',
              date: _announcementTimestamp(created),
            ),
            // P-9: acknowledge an announcement.
            acknowledged
                ? Padding(
                    padding: const EdgeInsets.only(top: 6, right: 6),
                    child: Row(mainAxisSize: MainAxisSize.min, children: [
                      Icon(Icons.done_all_rounded, size: 16, color: mint),
                      const SizedBox(width: 4),
                      Text('Acknowledged', style: TextStyle(color: mint, fontSize: 12, fontWeight: FontWeight.w700)),
                    ]),
                  )
                : TextButton.icon(
                    style: TextButton.styleFrom(foregroundColor: mint),
                    onPressed: () => _acknowledge(item),
                    icon: const Icon(Icons.check_circle_outline_rounded, size: 18),
                    label: const Text('Acknowledge'),
                  ),
          ],
        ),
      );
    }).toList(),
  );

  Future<void> _acknowledge(Map<String, dynamic> item) async {
    final id = int.tryParse('${item['id']}');
    final studentId = _studentId;
    if (id == null || studentId == null) return;
    try {
      await Api().acknowledgeAnnouncement(id, studentId);
      if (!mounted) return;
      setState(() {
        _announcements = _announcements
            .map((a) => a['id'] == item['id'] ? {...a, 'acknowledged_at': DateTime.now().toIso8601String()} : a)
            .toList();
      });
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Announcement acknowledged.')));
    } catch (error) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    }
  }

  String _announcementTimestamp(DateTime? date) {
    if (date == null) return 'Date and time unavailable';
    const weekdays = [
      'Monday',
      'Tuesday',
      'Wednesday',
      'Thursday',
      'Friday',
      'Saturday',
      'Sunday',
    ];
    const months = [
      'January',
      'February',
      'March',
      'April',
      'May',
      'June',
      'July',
      'August',
      'September',
      'October',
      'November',
      'December',
    ];
    final hour = date.hour % 12 == 0 ? 12 : date.hour % 12;
    final minute = date.minute.toString().padLeft(2, '0');
    final period = date.hour >= 12 ? 'PM' : 'AM';
    return '${weekdays[date.weekday - 1]}, ${date.day} ${months[date.month - 1]} '
        '${date.year} • $hour:$minute $period';
  }

  Widget _announcementCard({
    required IconData icon,
    required Color iconColor,
    required String category,
    required String title,
    required String description,
    required String date,
  }) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(.32),
        borderRadius: BorderRadius.circular(22),
        border: Border.all(
          color: mint.withOpacity(.10),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            crossAxisAlignment:
                CrossAxisAlignment.start,
            children: [
              Container(
                width: 44,
                height: 44,
                decoration: BoxDecoration(
                  color:
                      iconColor.withOpacity(.10),
                  borderRadius:
                      BorderRadius.circular(14),
                ),
                child: Icon(
                  icon,
                  color: iconColor,
                  size: 22,
                ),
              ),

              const SizedBox(width: 12),

              Expanded(
                child: Column(
                  crossAxisAlignment:
                      CrossAxisAlignment.start,
                  children: [
                    Wrap(
                      spacing: 7,
                      runSpacing: 6,
                      children: [
                        _categoryChip(
                          category,
                          iconColor,
                        ),
                      ],
                    ),

                    const SizedBox(height: 8),

                    Text(
                      title,
                      style: GoogleFonts.dmSans(
                        color: Colors.white,
                        fontSize: 14,
                        fontWeight:
                            FontWeight.w800,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),

          const SizedBox(height: 12),

          Text(
            description,
            style: GoogleFonts.dmSans(
              color: Colors.white60,
              fontSize: 11.5,
              height: 1.5,
            ),
          ),

          const SizedBox(height: 14),

          Divider(
            height: 1,
            color: Colors.white.withOpacity(.06),
          ),

          const SizedBox(height: 11),

          Row(
            children: [
              const Icon(
                Icons.schedule_rounded,
                color: Colors.white30,
                size: 16,
              ),

              const SizedBox(width: 6),

              Expanded(
                child: Text(
                  date,
                  softWrap: true,
                  style: GoogleFonts.dmSans(
                    color: Colors.white38,
                    fontSize: 10,
                  ),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _categoryChip(
    String text,
    Color color,
  ) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: 9,
        vertical: 5,
      ),
      decoration: BoxDecoration(
        color: color.withOpacity(.10),
        borderRadius: BorderRadius.circular(20),
      ),
      child: Text(
        text,
        style: GoogleFonts.dmSans(
          color: color,
          fontSize: 9,
          fontWeight: FontWeight.w700,
        ),
      ),
    );
  }
}
