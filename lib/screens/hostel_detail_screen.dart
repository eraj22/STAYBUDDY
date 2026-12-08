import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_map/flutter_map.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:latlong2/latlong.dart';
import 'package:url_launcher/url_launcher.dart';
import '../api.dart';
import '../theme.dart';
import '../utils/currency.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';
import 'student_booking_info_screen.dart';
import 'my_bookings_screen.dart';
import '../widgets/feature_ui.dart';
import 'student_features/hostel_card.dart';
import 'student_features/photo_gallery.dart';
import '../widgets/web_centered.dart';
import '../widgets/web_ink.dart';
import '../widgets/hostel_profile_info.dart';

class HostelDetailScreen extends StatefulWidget {
  final int id;
  /// Open the booking flow as soon as details load (used by Compare "Book Now").
  final bool openBooking;
  const HostelDetailScreen({super.key, required this.id, this.openBooking = false});

  @override
  State<HostelDetailScreen> createState() => _HostelDetailScreenState();
}

class _HostelDetailScreenState extends State<HostelDetailScreen> {
  final api = Api();
  Map<String, dynamic>? hostel;
  String? _error;
  bool _loading = true;
  bool _isFav = false;
  Map<String, dynamic>? _match;
  List<Map<String, dynamic>> _similar = [];
  bool _bookingOpened = false;
  // 10.23: only students who stayed here may write a review.
  bool _canReview = false;

  Future<void> _openBookingFlow() async {
    api.logInteraction(widget.id, 'book');
    try {
      final bookings = await api.getBookings();
      final alreadyRequested = bookings.whereType<Map>().any((raw) {
        final booking = Map<String, dynamic>.from(raw);
        final status = booking['status']?.toString().toLowerCase();
        return booking['hostel_id']?.toString() == widget.id.toString() &&
            (status == 'pending' || status == 'confirmed');
      });
      if (!mounted) return;
      if (alreadyRequested) {
        Navigator.push(
          context,
          MaterialPageRoute(builder: (_) => const MyBookingsScreen()),
        );
        return;
      }
    } catch (_) {
      // A failed duplicate check must not prevent a new student from booking.
    }
    if (!mounted) return;
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) => StudentBookingInfoScreen(
          hostelId: widget.id,
          hostelName: hostel!['name'] ?? 'Hostel',
          hostelType: hostel!['hostel_type'] ?? '',
          city: hostel!['city'] ?? '',
          address: hostel!['address'] ?? '',
          pricePerMonth: int.tryParse('${hostel!['single_room_price'] ?? 0}') ?? 0,
          distanceKm: 0,
          rating: double.tryParse('${hostel!['average_rating'] ?? ''}'),
        ),
      ),
    );
  }

  Future<void> _checkCanReview() async {
    try {
      final bookings = await api.getBookings();
      final ok = bookings.whereType<Map>().any((raw) {
        final status = raw['status']?.toString().toLowerCase();
        return raw['hostel_id']?.toString() == widget.id.toString() && (status == 'confirmed' || status == 'completed');
      });
      if (mounted && ok != _canReview) setState(() => _canReview = ok);
    } catch (_) {}
  }

  @override
  void initState() {
    super.initState();
    _loadHostel();
  }

  Future<void> _loadHostel() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final data = await api
          .getHostelDetail(widget.id)
          .timeout(const Duration(seconds: 12));
      if (!mounted) return;
      setState(() {
        hostel = data;
        _loading = false;
      });
      _afterLoad();
      _checkCanReview();
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _error = error.toString().replaceFirst('Exception: ', '');
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return ResponsiveShell(
      child: Scaffold(
        backgroundColor: Colors.transparent,
        body: VideoBackground(
          webMaxWidth: WebCentered.page,
          assetPath: 'assets/images/background.mp4',
          overlayOpacity: .48,
          tintColor: AppTheme.tealDeep,
          tintOpacity: .28,
          cardMargin: const EdgeInsets.all(12),
          cardRadius: 30,
          cardColor: AppTheme.bg.withOpacity(.97),
          child: _loading
              ? const Center(
                  child: CircularProgressIndicator(color: AppTheme.teal),
                )
              : _error != null
              ? _errorState()
              : _buildContent(context),
        ),
      ),
    );
  }

  Widget _errorState() => Center(
    child: Padding(
      padding: const EdgeInsets.all(24),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            width: 70,
            height: 70,
            decoration: BoxDecoration(
              color: AppTheme.teal.withOpacity(.10),
              shape: BoxShape.circle,
            ),
            child: Icon(
              Icons.wifi_off_rounded,
              color: WebInk.accent(context),
              size: 32,
            ),
          ),
          const SizedBox(height: 14),
          Text(
            'Hostel details unavailable',
            style: GoogleFonts.dmSans(
              fontSize: 22,
              fontWeight: FontWeight.w700,
              color: WebInk.primary(context),
            ),
          ),
          const SizedBox(height: 7),
          Text(
            _error ?? 'Unable to load this published hostel.',
            textAlign: TextAlign.center,
            style: GoogleFonts.dmSans(
              fontSize: 12,
              color: WebInk.secondary(context),
            ),
          ),
          const SizedBox(height: 16),
          FilledButton.icon(
            onPressed: _loadHostel,
            icon: const Icon(Icons.refresh_rounded),
            label: const Text('Try again'),
          ),
        ],
      ),
    ),
  );

  Widget _buildContent(BuildContext context) {
    final name = hostel!['name'] ?? 'Hostel';
    final city = hostel!['city'] ?? '';
    final address = hostel!['address'] ?? '';
    final description = hostelAboutText(hostel!['description']);
    final avail = hostel!['available_capacity'] ?? 0;
    final total = hostel!['total_capacity'] ?? 0;
    final reviews = (hostel!['reviews'] ?? []) as List;

    return Column(
      children: [
        Expanded(
          child: CustomScrollView(
            slivers: [
              // Hero
              SliverToBoxAdapter(child: _buildHero(context, name, city)),

              // Content
              SliverPadding(
                padding: const EdgeInsets.fromLTRB(20, 20, 20, 0),
                sliver: SliverList(
                  delegate: SliverChildListDelegate([
                    // Address
                    if (address.isNotEmpty) ...[
                      Row(
                        children: [
                          Icon(
                            Icons.location_on_rounded,
                            size: 14,
                            color: WebInk.muted(context),
                          ),
                          const SizedBox(width: 4),
                          Expanded(
                            child: Text(
                              address,
                              style: GoogleFonts.dmSans(
                                fontSize: 12,
                                color: WebInk.muted(context),
                              ),
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 20),
                    ],

                    // Stat cards
                    _buildStatGrid(avail, total),
                    const SizedBox(height: 24),

                    // Prices and room types come directly from the published
                    // hostel record; do not show invented room prices.
                    _buildPricing(),
                    const SizedBox(height: 24),

                    // Description
                    if (description.isNotEmpty) ...[
                      _sectionLabel('About'),
                      const SizedBox(height: 8),
                      Text(
                        description,
                        style: GoogleFonts.dmSans(
                          fontSize: 14,
                          color: WebInk.secondary(context),
                          height: 1.55,
                        ),
                      ),
                      const SizedBox(height: 24),
                    ],

                    // Amenities (static showcase)
                    _sectionLabel('Amenities'),
                    const SizedBox(height: 10),
                    _buildAmenities(),
                    const SizedBox(height: 24),

                    _buildRulesAndMess(),
                    const SizedBox(height: 24),

                    _buildLocationSection(),
                    const SizedBox(height: 24),

                    if (_match != null) ...[
                      _sectionLabel('AI match for you'),
                      const SizedBox(height: 10),
                      FeatureCard(child: AiMatchBreakdown(score: _match!)),
                      const SizedBox(height: 12),
                    ],

                    // Reviews
                    Row(
                      children: [
                        Expanded(child: _sectionLabel('Reviews (${reviews.length})')),
                        if (_canReview)
                        TextButton.icon(
                          onPressed: _writeReview,
                          icon: const Icon(Icons.rate_review_outlined, size: 18),
                          label: const Text('Write a review'),
                        ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    ...reviews.map((r) => _ReviewCard(review: r)),

                    if (reviews.isEmpty)
                      Container(
                        padding: const EdgeInsets.all(20),
                        decoration: BoxDecoration(
                          color: WebInk.card(context),
                          borderRadius: BorderRadius.circular(14),
                          border: Border.all(
                            color: WebInk.border(context),
                            width: 0.5,
                          ),
                        ),
                        child: Center(
                          child: Text(
                            'No reviews yet.',
                            style: GoogleFonts.dmSans(
                              color: WebInk.muted(context),
                              fontSize: 13,
                            ),
                          ),
                        ),
                      ),

                    if (_similar.isNotEmpty) ...[
                      const SizedBox(height: 24),
                      _sectionLabel('Similar hostels'),
                      const SizedBox(height: 10),
                      _buildSimilar(),
                    ],

                    const SizedBox(height: 20),
                  ]),
                ),
              ),
            ],
          ),
        ),

        // Sticky bottom bar
        _buildBottomBar(),
      ],
    );
  }

  Widget _buildHero(BuildContext context, String name, String city) {
    final photos = mediaUrls(hostel!['media']);
    return Stack(
      children: [
        if (photos.isNotEmpty)
          Stack(children: [
            PhotoCarousel(urls: photos, height: 260),
            Positioned(
              left: 0,
              right: 0,
              bottom: 0,
              child: IgnorePointer(
                child: Container(
                  padding: const EdgeInsets.fromLTRB(18, 30, 70, 14),
                  decoration: BoxDecoration(
                    borderRadius: const BorderRadius.vertical(bottom: Radius.circular(18)),
                    gradient: LinearGradient(begin: Alignment.topCenter, end: Alignment.bottomCenter, colors: [Colors.transparent, Colors.black.withValues(alpha: 0.65)]),
                  ),
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    Text(name, style: GoogleFonts.dmSans(fontSize: 22, fontWeight: FontWeight.w700, color: Colors.white)),
                    Text(city, style: GoogleFonts.dmSans(fontSize: 13, color: Colors.white70)),
                  ]),
                ),
              ),
            ),
          ])
        else Container(
          height: 230,
          decoration: const BoxDecoration(
            gradient: LinearGradient(
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
              colors: [Color(0xFF1D9E75), AppTheme.teal, AppTheme.tealDeep],
            ),
          ),
          child: SafeArea(
            child: Center(
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Container(
                    width: 70,
                    height: 70,
                    decoration: BoxDecoration(
                      color: Colors.white.withOpacity(0.15),
                      shape: BoxShape.circle,
                    ),
                    child: const Icon(
                      Icons.business_rounded,
                      size: 34,
                      color: Colors.white,
                    ),
                  ),
                  const SizedBox(height: 12),
                  Text(
                    name,
                    style: GoogleFonts.dmSans(
                      fontSize: 22,
                      fontWeight: FontWeight.w700,
                      color: Colors.white,
                    ),
                    textAlign: TextAlign.center,
                  ),
                  const SizedBox(height: 4),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      const Icon(
                        Icons.location_on_rounded,
                        size: 14,
                        color: Colors.white70,
                      ),
                      const SizedBox(width: 3),
                      Text(
                        city,
                        style: GoogleFonts.dmSans(
                          fontSize: 13,
                          color: Colors.white.withOpacity(0.75),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ),

        // Back button
        Positioned(
          top: MediaQuery.of(context).padding.top + 8,
          left: 12,
          child: _heroButton(
            child: const Icon(
              Icons.arrow_back_rounded,
              size: 20,
              color: Colors.white,
            ),
            onTap: () => Navigator.pop(context),
          ),
        ),

        // Favourite button
        Positioned(
          top: MediaQuery.of(context).padding.top + 8,
          right: 12,
          child: _heroButton(
            child: Icon(
              _isFav ? Icons.favorite_rounded : Icons.favorite_border_rounded,
              size: 20,
              color: _isFav ? Colors.redAccent : Colors.white,
            ),
            onTap: _toggleFavourite,
          ),
        ),
      ],
    );
  }

  // ---- UC8 / UC9 additions ---------------------------------------------------

  Future<void> _afterLoad() async {
    api.logInteraction(widget.id, 'view');
    try {
      await FavouriteStore.instance.load();
      if (mounted) setState(() => _isFav = FavouriteStore.instance.isFavourite(widget.id));
    } catch (_) {}
    try {
      final scores = await api.matchScores([widget.id]);
      if (mounted) setState(() => _match = scores[widget.id]);
    } catch (_) {}
    try {
      final similar = await api.similarHostels(widget.id);
      if (mounted) setState(() => _similar = similar);
    } catch (_) {}
    if (widget.openBooking && !_bookingOpened && mounted) {
      _bookingOpened = true;
      _openBookingFlow();
    }
  }

  Future<void> _toggleFavourite() async {
    try {
      final now = await FavouriteStore.instance.toggle(widget.id);
      if (!mounted) return;
      setState(() => _isFav = now);
      showSnack(context, now ? 'Saved to favourites' : 'Removed from favourites');
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
    }
  }

  String get _shareText {
    final h = hostel!;
    final lat = h['latitude'], lng = h['longitude'];
    final map = lat != null && lng != null ? '\nMap: https://www.google.com/maps/search/?api=1&query=$lat,$lng' : '';
    return 'Check out ${h['name']} on StayBuddy — ${h['area'] ?? ''} ${h['city'] ?? ''}. ${priceLabel(h)}.$map';
  }

  Future<void> _share() async {
    if (hostel == null) return;
    api.logInteraction(widget.id, 'share');
    await showModalBottomSheet(
      context: context,
      backgroundColor: AppTheme.card,
      builder: (ctx) => SafeArea(
        child: Column(mainAxisSize: MainAxisSize.min, children: [
          const SizedBox(height: 8),
          ListTile(
            leading: const Icon(Icons.copy_rounded, color: AppTheme.teal),
            title: const Text('Copy details'),
            onTap: () async {
              await Clipboard.setData(ClipboardData(text: _shareText));
              if (ctx.mounted) Navigator.pop(ctx);
              if (mounted) showSnack(context, 'Hostel details copied');
            },
          ),
          ListTile(
            leading: const Icon(Icons.chat_rounded, color: AppTheme.green),
            title: const Text('Share on WhatsApp'),
            onTap: () {
              Navigator.pop(ctx);
              launchUrl(Uri.parse('https://wa.me/?text=${Uri.encodeComponent(_shareText)}'), mode: LaunchMode.externalApplication);
            },
          ),
          ListTile(
            leading: const Icon(Icons.email_outlined, color: AppTheme.teal),
            title: const Text('Share by email'),
            onTap: () {
              Navigator.pop(ctx);
              launchUrl(Uri.parse('mailto:?subject=${Uri.encodeComponent('${hostel!['name']} on StayBuddy')}&body=${Uri.encodeComponent(_shareText)}'));
            },
          ),
        ]),
      ),
    );
  }

  Future<void> _openDirections() async {
    final lat = hostel?['latitude'], lng = hostel?['longitude'];
    if (lat == null || lng == null) return;
    await launchUrl(Uri.parse('https://www.google.com/maps/dir/?api=1&destination=$lat,$lng'), mode: LaunchMode.externalApplication);
  }

  Widget _buildLocationSection() {
    final lat = double.tryParse('${hostel!['latitude'] ?? ''}');
    final lng = double.tryParse('${hostel!['longitude'] ?? ''}');
    if (lat == null || lng == null) return const SizedBox.shrink();
    final point = LatLng(lat, lng);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        _sectionLabel('Location'),
        const SizedBox(height: 10),
        ClipRRect(
          borderRadius: BorderRadius.circular(16),
          child: SizedBox(
            height: 170,
            child: FlutterMap(
              options: MapOptions(initialCenter: point, initialZoom: 15, interactionOptions: const InteractionOptions(flags: InteractiveFlag.pinchZoom | InteractiveFlag.drag)),
              children: [
                TileLayer(urlTemplate: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png', userAgentPackageName: 'staybuddy_student'),
                MarkerLayer(markers: [
                  Marker(point: point, width: 44, height: 44, child: Icon(Icons.location_on_rounded, color: WebInk.accent(context), size: 44)),
                ]),
              ],
            ),
          ),
        ),
        const SizedBox(height: 8),
        Row(children: [
          Expanded(
            child: Text('${hostel!['address'] ?? ''}', style: GoogleFonts.dmSans(fontSize: 13, color: WebInk.secondary(context))),
          ),
          FilledButton.tonalIcon(onPressed: _openDirections, icon: const Icon(Icons.directions_rounded, size: 18), label: const Text('Directions')),
        ]),
      ],
    );
  }

  Widget _buildSimilar() {
    return SizedBox(
      height: 200,
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        itemCount: _similar.length,
        separatorBuilder: (_, _) => const SizedBox(width: 10),
        itemBuilder: (context, i) {
          final h = _similar[i];
          final photos = mediaUrls(h['media']);
          return GestureDetector(
            onTap: () => Navigator.push(context, MaterialPageRoute(builder: (_) => HostelDetailScreen(id: asInt(h['id'])!))),
            child: Container(
              width: 180,
              decoration: BoxDecoration(color: WebInk.card(context), borderRadius: BorderRadius.circular(16), border: Border.all(color: WebInk.border(context))),
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                NetworkPhoto(photos.isEmpty ? null : photos.first, height: 105, width: 180, borderRadius: const BorderRadius.vertical(top: Radius.circular(16))),
                Padding(
                  padding: const EdgeInsets.all(10),
                  child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    Text('${h['name']}', maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(fontWeight: FontWeight.w800)),
                    Text('${h['area'] ?? h['city'] ?? ''}', maxLines: 1, style: GoogleFonts.dmSans(fontSize: 12, color: WebInk.secondary(context))),
                    const SizedBox(height: 4),
                    Text(priceLabel(h), style: GoogleFonts.dmSans(fontSize: 13, fontWeight: FontWeight.w700, color: WebInk.accent(context))),
                  ]),
                ),
              ]),
            ),
          );
        },
      ),
    );
  }

  Future<void> _writeReview() async {
    int overall = 4, clean = 4, facilities = 4, management = 4;
    final text = TextEditingController();
    final submitted = await showDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) {
          Widget stars(String label, int value, ValueChanged<int> onChanged) => Row(children: [
                SizedBox(width: 100, child: Text(label)),
                ...List.generate(5, (i) => IconButton(
                      visualDensity: VisualDensity.compact,
                      onPressed: () => setLocal(() => onChanged(i + 1)),
                      icon: Icon(i < value ? Icons.star_rounded : Icons.star_border_rounded, color: AppTheme.amber),
                    )),
              ]);
          return AlertDialog(
            title: const Text('Write a review'),
            content: SingleChildScrollView(
              child: Column(mainAxisSize: MainAxisSize.min, children: [
                stars('Overall', overall, (v) => overall = v),
                stars('Cleanliness', clean, (v) => clean = v),
                stars('Facilities', facilities, (v) => facilities = v),
                stars('Management', management, (v) => management = v),
                TextField(controller: text, maxLines: 4, decoration: const InputDecoration(hintText: 'Share your experience (optional)')),
              ]),
            ),
            actions: [
              TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
              FilledButton(style: FilledButton.styleFrom(backgroundColor: AppTheme.teal), onPressed: () => Navigator.pop(ctx, true), child: const Text('Submit')),
            ],
          );
        },
      ),
    );
    if (submitted != true || !mounted) return;
    final ok = await runAction(
      context,
      () => api.submitReview(
        hostelId: widget.id,
        overallRating: overall.toDouble(),
        cleanliness: clean.toDouble(),
        facilities: facilities.toDouble(),
        management: management.toDouble(),
        textReview: text.text.trim().isEmpty ? null : text.text.trim(),
      ),
      success: 'Thanks for your review!',
    );
    if (ok) _loadHostel();
  }

  Widget _heroButton({required Widget child, required VoidCallback onTap}) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        width: 38,
        height: 38,
        decoration: BoxDecoration(
          color: Colors.black.withOpacity(0.22),
          shape: BoxShape.circle,
          border: Border.all(color: Colors.white.withOpacity(0.2)),
        ),
        child: Center(child: child),
      ),
    );
  }

  Widget _buildStatGrid(int avail, int total) {
    final occupancy = total > 0 ? ((total - avail) / total * 100).round() : 0;
    return Row(
      children: [
        _StatCard(value: '$avail', label: 'Available', icon: Icons.bed_rounded),
        const SizedBox(width: 10),
        _StatCard(
          value: '$total',
          label: 'Capacity',
          icon: Icons.people_rounded,
        ),
        const SizedBox(width: 10),
        _StatCard(
          value: '$occupancy%',
          label: 'Occupied',
          icon: Icons.pie_chart_rounded,
          highlight: occupancy > 80,
        ),
      ],
    );
  }

  Widget _sectionLabel(String text) {
    return Text(
      text,
      style: GoogleFonts.dmSans(
        fontSize: 16,
        fontWeight: FontWeight.w700,
        color: WebInk.primary(context),
      ),
    );
  }

  Widget _buildAmenities() {
    final names = <String>{
      if (hostel?['amenities'] is List)
        ...(hostel!['amenities'] as List).map((e) => e.toString()),
      if (hostel?['facilities'] is List)
        ...(hostel!['facilities'] as List).map((e) => e.toString()),
    }.where((e) => e.trim().isNotEmpty).toList();
    if (names.isEmpty) {
      return Text(
        'No amenities listed yet.',
        style: GoogleFonts.dmSans(color: WebInk.muted(context), fontSize: 13),
      );
    }
    IconData iconFor(String name) {
      final value = name.toLowerCase();
      if (value.contains('wifi') || value.contains('internet'))
        return Icons.wifi_rounded;
      if (value.contains('security') || value.contains('guard'))
        return Icons.security_rounded;
      if (value.contains('parking')) return Icons.local_parking_rounded;
      if (value.contains('mess') ||
          value.contains('food') ||
          value.contains('meal'))
        return Icons.restaurant_rounded;
      if (value.contains('laundry')) return Icons.local_laundry_service_rounded;
      if (value.contains('cctv') || value.contains('camera'))
        return Icons.videocam_rounded;
      if (value.contains('water')) return Icons.water_drop_rounded;
      if (value.contains('power') || value.contains('generator'))
        return Icons.bolt_rounded;
      return Icons.check_circle_outline_rounded;
    }

    return Wrap(
      spacing: 8,
      runSpacing: 8,
      children: names.map((name) {
        return Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
          decoration: BoxDecoration(
            color: AppTheme.teal.withOpacity(0.07),
            borderRadius: BorderRadius.circular(10),
            border: Border.all(
              color: AppTheme.teal.withOpacity(0.18),
              width: 0.5,
            ),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(iconFor(name), size: 15, color: WebInk.accent(context)),
              const SizedBox(width: 5),
              Text(
                name,
                style: GoogleFonts.dmSans(
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                  color: WebInk.accent(context),
                ),
              ),
            ],
          ),
        );
      }).toList(),
    );
  }

  Widget _buildPricing() {
    final prices =
        <Map<String, dynamic>>[
              {'label': 'Single room', 'value': hostel?['single_room_price']},
              {'label': 'Double room', 'value': hostel?['double_room_price']},
              {'label': 'Dorm room', 'value': hostel?['dorm_room_price']},
            ]
            .where(
              (item) =>
                  item['value'] != null && item['value'].toString() != '0',
            )
            .toList();
    final types = hostel?['room_types_available'];
    final typeNames = types is List
        ? types
              .map((e) => e.toString())
              .where((e) => e.trim().isNotEmpty)
              .toList()
        : <String>[];
    if (prices.isEmpty && typeNames.isEmpty) return const SizedBox.shrink();
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        _sectionLabel('Rent & Room Options'),
        const SizedBox(height: 10),
        if (prices.isNotEmpty)
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: prices
                .map(
                  (item) => Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 10,
                    ),
                    decoration: BoxDecoration(
                      color: WebInk.card(context),
                      borderRadius: BorderRadius.circular(12),
                      border: Border.all(color: WebInk.border(context)),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          item['label'].toString(),
                          style: GoogleFonts.dmSans(
                            fontSize: 11,
                            color: WebInk.muted(context),
                          ),
                        ),
                        Text(
                          '${formatPkr(item['value'])} / month',
                          style: GoogleFonts.dmSans(
                            fontSize: 13,
                            fontWeight: FontWeight.w700,
                            color: ResponsiveShell.isWebPreview(context) ? Colors.white : AppTheme.tealDeep,
                          ),
                        ),
                      ],
                    ),
                  ),
                )
                .toList(),
          ),
        if (typeNames.isNotEmpty) ...[
          const SizedBox(height: 10),
          Text(
            'Available types: ${typeNames.join(' · ')}',
            style: GoogleFonts.dmSans(
              fontSize: 12,
              color: WebInk.secondary(context),
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildRulesAndMess() {
    final rules = hostel?['rules'];
    final ruleNames = rules is List
        ? rules
              .map((e) => e.toString())
              .where((e) => e.trim().isNotEmpty)
              .toList()
        : <String>[];
    final groups = hostelInfoGroups(Map<String, dynamic>.from(hostel ?? const {}));
    if (ruleNames.isEmpty && groups.isEmpty) return const SizedBox.shrink();
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        for (final g in groups) ...[
          _sectionLabel(g.title == 'Mess & food' ? 'Food & Mess' : g.title),
          const SizedBox(height: 8),
          _factsPanel(g.icon, g.rows),
          const SizedBox(height: 18),
        ],
        if (ruleNames.isNotEmpty) ...[
          _sectionLabel('Hostel Rules'),
          const SizedBox(height: 8),
          ...ruleNames.map(
            (rule) => Padding(
              padding: const EdgeInsets.only(bottom: 7),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Icon(
                    Icons.check_circle_outline_rounded,
                    size: 16,
                    color: WebInk.accent(context),
                  ),
                  const SizedBox(width: 7),
                  Expanded(
                    child: Text(
                      rule,
                      style: GoogleFonts.dmSans(
                        fontSize: 12,
                        color: WebInk.secondary(context),
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }

  /// Label / value rows inside a tinted panel (Food & Mess, Safety, ...).
  Widget _factsPanel(IconData icon, List<MapEntry<String, String>> rows) => Container(
    width: double.infinity,
    padding: const EdgeInsets.fromLTRB(13, 11, 13, 5),
    decoration: BoxDecoration(
      color: AppTheme.teal.withOpacity(.06),
      borderRadius: BorderRadius.circular(13),
      border: Border.all(color: AppTheme.teal.withOpacity(.15)),
    ),
    child: Column(
      children: rows
          .map((r) => Padding(
                padding: const EdgeInsets.only(bottom: 7),
                child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Icon(icon, size: 15, color: WebInk.accent(context)),
                  const SizedBox(width: 8),
                  SizedBox(
                    width: 104,
                    child: Text(r.key, style: GoogleFonts.dmSans(fontSize: 12, color: WebInk.muted(context))),
                  ),
                  Expanded(
                    child: Text(r.value, style: GoogleFonts.dmSans(fontSize: 12.5, fontWeight: FontWeight.w700, color: WebInk.primary(context), height: 1.35)),
                  ),
                ]),
              ))
          .toList(),
    ),
  );

  Widget _buildBottomBar() {
    return Container(
      padding: EdgeInsets.fromLTRB(
        20,
        14,
        20,
        14 + MediaQuery.of(context).padding.bottom,
      ),
      decoration: ResponsiveShell.isWebPreview(context)
          ? null
          : BoxDecoration(
              color: AppTheme.card,
              border: Border(top: BorderSide(color: AppTheme.border, width: 0.5)),
            ),
      child: Row(
        children: [
          Expanded(
            child: SizedBox(
              height: 50,
              child: ElevatedButton(
                onPressed: _openBookingFlow,
                style: ElevatedButton.styleFrom(
                  backgroundColor: AppTheme.teal,
                  foregroundColor: Colors.white,
                  elevation: 0,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(14),
                  ),
                ),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    const Icon(Icons.hotel_rounded, size: 18),
                    const SizedBox(width: 8),
                    Text(
                      'Book Now',
                      style: GoogleFonts.dmSans(
                        fontSize: 16,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
          const SizedBox(width: 12),
          Container(
            width: 50,
            height: 50,
            decoration: BoxDecoration(
              color: WebInk.surfaceAlt(context),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: WebInk.border(context), width: 0.5),
            ),
            child: IconButton(
              tooltip: 'Share',
              onPressed: _share,
              icon: Icon(
                Icons.share_rounded,
                size: 20,
                color: WebInk.secondary(context),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _StatCard extends StatelessWidget {
  final String value;
  final String label;
  final IconData icon;
  final bool highlight;

  const _StatCard({
    required this.value,
    required this.label,
    required this.icon,
    this.highlight = false,
  });

  @override
  Widget build(BuildContext context) {
    return Expanded(
      child: Container(
        padding: const EdgeInsets.symmetric(vertical: 14, horizontal: 10),
        decoration: BoxDecoration(
          color: WebInk.card(context),
          borderRadius: BorderRadius.circular(14),
          border: Border.all(
            color: highlight ? AppTheme.teal.withOpacity(0.3) : WebInk.border(context),
            width: 0.5,
          ),
        ),
        child: Column(
          children: [
            Icon(icon, size: 20, color: WebInk.accent(context)),
            const SizedBox(height: 6),
            Text(
              value,
              style: GoogleFonts.dmSans(
                fontSize: 18,
                fontWeight: FontWeight.w700,
                color: WebInk.accent(context),
              ),
            ),
            Text(
              label,
              style: GoogleFonts.dmSans(
                fontSize: 11,
                color: WebInk.muted(context),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _ReviewCard extends StatelessWidget {
  final dynamic review;
  const _ReviewCard({required this.review});

  @override
  Widget build(BuildContext context) {
    final rating = (review['overall_rating'] ?? 0) as num;
    final text = review['text_review'] ?? '';

    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: Container(
        padding: const EdgeInsets.all(14),
        decoration: BoxDecoration(
          color: WebInk.card(context),
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: WebInk.border(context), width: 0.5),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            // Stars
            Row(
              children: [
                ...List.generate(5, (i) {
                  return Icon(
                    i < rating.round()
                        ? Icons.star_rounded
                        : Icons.star_outline_rounded,
                    size: 16,
                    color: const Color(0xFFEF9F27),
                  );
                }),
                const SizedBox(width: 8),
                Text(
                  '$rating / 5',
                  style: GoogleFonts.dmSans(
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: const Color(0xFFBA7517),
                  ),
                ),
              ],
            ),
            if (text.isNotEmpty) ...[
              const SizedBox(height: 8),
              Text(
                text,
                style: GoogleFonts.dmSans(
                  fontSize: 13,
                  color: WebInk.secondary(context),
                  height: 1.5,
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
