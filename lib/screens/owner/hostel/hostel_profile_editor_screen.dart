import '../../../widgets/video_background.dart';
import '../../owner_floor_room_setup_screen.dart';
import '../../owner_hostel_map_screen.dart';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_map/flutter_map.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:image_picker/image_picker.dart';
import 'package:latlong2/latlong.dart';
import 'package:video_player/video_player.dart';

import '../../../api.dart';
import '../../../theme.dart';
import '../../../utils/currency.dart';
import '../../../widgets/responsive_shell.dart';
import '../../../models/owner_section_edit.dart';
import '../../owner_step_facilities.dart';
import '../../owner_steps_mess_safety_rules.dart';
import '../../../widgets/web_centered.dart';

class HostelProfileEditorScreen extends StatefulWidget {
  final String hostelName;
  final int? hostelId;
  final String initialSection;

  const HostelProfileEditorScreen({
    super.key,
    required this.hostelName,
    this.hostelId,
    this.initialSection = 'details',
  });

  @override
  State<HostelProfileEditorScreen> createState() =>
      _HostelProfileEditorScreenState();
}

class _HostelProfileEditorScreenState extends State<HostelProfileEditorScreen> {
  final _formKey = GlobalKey<FormState>();
  final _detailsKey = GlobalKey();
  final _locationKey = GlobalKey();
  final _photosKey = GlobalKey();
  final _picker = ImagePicker();

  final Map<String, TextEditingController> _c = {
    for (final key in [
      'name',
      'city',
      'area',
      'address',
      'university',
      'description',
      'phone',
      'email',
      'floors',
      'latitude',
      'longitude',
      'rules',
      'mess_charges',
      'meals_per_day',
      'meal_type',
      'meal_timings',
      'menu_items',
      'curfew_time',
      'attendance_type',
      'guest_policy',
      'payment_methods',
      'fine_details',
      'cctv_areas',
      'guard_shifts',
    ])
      key: TextEditingController(),
  };

  int? _hostelId;
  int _rooms = 0;
  int _beds = 0;
  int _available = 0;
  String _type = 'girls';
  bool _loading = true;
  bool _saving = false;
  final Set<String> _facilities = {};
  List<Map<String, dynamic>> _media = [];
  List<Map<String, dynamic>> _roomTypes = [];
  Map<String, dynamic> _policies = {};
  final List<LatLng> _attendanceBoundary = [];
  bool _editingBoundary = false;

  static const _facilityChoices = [
    'WiFi',
    'CCTV',
    'Laundry',
    'Mess',
    'Parking',
    'Security',
    'Generator',
    'Fridge',
    'Study Room',
    'Library',
    'Hot Water',
    'Common Areas',
    'Water Filter',
    'Transport',
  ];

  @override
  void initState() {
    super.initState();
    _c['name']!.text = widget.hostelName;
    _load();
  }

  List<dynamic> _list(dynamic value) => value is List ? value : const [];
  Map<String, dynamic> _map(dynamic value) =>
      value is Map ? Map<String, dynamic>.from(value) : {};
  bool _flag(String key) => _policies[key] == true;
  List<String> _split(String text) => text
      .split(RegExp(r'[,\n]'))
      .map((e) => e.trim())
      .where((e) => e.isNotEmpty)
      .toList();
  String _join(dynamic value) =>
      _list(value).map((e) => e.toString()).join(', ');

  Future<void> _load() async {
    try {
      final rows = await Api().getOwnerHostels();
      Map<String, dynamic>? hostel;
      for (final raw in rows.whereType<Map>()) {
        final item = Map<String, dynamic>.from(raw);
        if (widget.hostelId != null
            ? item['id'].toString() == widget.hostelId.toString()
            : item['name']?.toString().trim().toLowerCase() ==
                  widget.hostelName.trim().toLowerCase()) {
          hostel = item;
          break;
        }
      }
      if (hostel == null) throw Exception('No hostel found for this owner.');

      _hostelId = int.tryParse(hostel['id']?.toString() ?? '');
      void text(String key, dynamic value) =>
          _c[key]!.text = value?.toString() ?? '';
      text('name', hostel['name']);
      text('city', hostel['city']);
      text('area', hostel['area']);
      text('address', hostel['address']);
      text('university', hostel['university']);
      text(
        'description',
        hostelProfileSummary(hostel['description']?.toString() ?? ''),
      );
      text('phone', hostel['contact_phone']);
      text('email', hostel['contact_email']);
      text('floors', hostel['floors']);
      text('latitude', hostel['latitude']);
      text('longitude', hostel['longitude']);
      _attendanceBoundary
        ..clear()
        ..addAll(
          _list(hostel['attendance_boundary']).whereType<Map>().map(
            (point) => LatLng(
              (point['latitude'] as num).toDouble(),
              (point['longitude'] as num).toDouble(),
            ),
          ),
        );
      _type =
          hostel['hostel_type']?.toString().toLowerCase().contains('boy') ==
              true
          ? 'boys'
          : 'girls';
      _rooms = int.tryParse(hostel['total_rooms']?.toString() ?? '') ?? 0;
      _beds = int.tryParse(hostel['total_capacity']?.toString() ?? '') ?? 0;
      _available =
          int.tryParse(hostel['available_capacity']?.toString() ?? '') ?? 0;

      _facilities
        ..clear()
        ..addAll(
          <dynamic>{
            ..._list(hostel['amenities']),
            ..._list(hostel['facilities']),
          }.map((e) => e.toString()).where((e) => e.isNotEmpty),
        );
      text('rules', _list(hostel['rules']).join('\n'));
      _policies = _map(hostel['mess_info']);
      for (final key in [
        'mess_charges',
        'meals_per_day',
        'meal_type',
        'curfew_time',
        'attendance_type',
        'guest_policy',
        'fine_details',
      ]) {
        text(key, _policies[key]);
      }
      for (final key in [
        'meal_timings',
        'menu_items',
        'payment_methods',
        'cctv_areas',
        'guard_shifts',
      ]) {
        text(key, _join(_policies[key]));
      }
      _media = _list(
        hostel['media'],
      ).whereType<Map>().map((e) => Map<String, dynamic>.from(e)).toList();
      _roomTypes = _list(
        hostel['room_types_available'],
      ).whereType<Map>().map((e) => Map<String, dynamic>.from(e)).toList();

      if (!mounted) return;
      setState(() => _loading = false);
      WidgetsBinding.instance.addPostFrameCallback((_) {
        final key = widget.initialSection == 'photos'
            ? _photosKey
            : widget.initialSection == 'location'
            ? _locationKey
            : _detailsKey;
        if (key.currentContext != null) {
          Scrollable.ensureVisible(
            key.currentContext!,
            duration: const Duration(milliseconds: 450),
            curve: Curves.easeOut,
          );
        }
      });
    } catch (error) {
      if (!mounted) return;
      setState(() => _loading = false);
      _message('Could not load hostel details: $error', error: true);
    }
  }

  Future<void> _pickPhoto() async {
    if (_media.length >= 6) {
      _message('Maximum 6 hostel photos allowed.', error: true);
      return;
    }
    final file = await _picker.pickImage(
      source: ImageSource.gallery,
      imageQuality: 65,
      maxWidth: 1600,
    );
    if (file == null) return;
    final bytes = await file.readAsBytes();
    if (bytes.length > 1500000) {
      _message('Photo 1.5 MB se choti select karein.', error: true);
      return;
    }
    final mime = file.name.toLowerCase().endsWith('.png') ? 'png' : 'jpeg';
    setState(() {
      _media.add({
        'type': 'image',
        'name': file.name,
        'data_url': 'data:image/$mime;base64,${base64Encode(bytes)}',
      });
    });
  }

  Future<void> _pickVideo() async {
    if (_media.length >= 6) {
      _message('Maximum 6 photos or videos allowed.', error: true);
      return;
    }
    final file = await _picker.pickVideo(
      source: ImageSource.gallery,
      maxDuration: const Duration(minutes: 2),
    );
    if (file == null) return;
    final bytes = await file.readAsBytes();
    if (bytes.length > 10000000) {
      _message('Video 10 MB se choti select karein.', error: true);
      return;
    }
    final lower = file.name.toLowerCase();
    final mime = lower.endsWith('.webm')
        ? 'video/webm'
        : lower.endsWith('.mov')
        ? 'video/quicktime'
        : 'video/mp4';
    setState(() {
      _media.add({
        'type': 'video',
        'name': file.name,
        'data_url': 'data:$mime;base64,${base64Encode(bytes)}',
      });
    });
  }

  void _showAddMediaOptions() {
    showModalBottomSheet(
      context: context,
      useRootNavigator: false,
      backgroundColor: const Color(0xFF073638),
      builder: (sheetContext) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(18, 14, 18, 22),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Text(
                'Add hostel media',
                style: TextStyle(
                  color: Colors.white,
                  fontSize: 18,
                  fontWeight: FontWeight.w700,
                ),
              ),
              const SizedBox(height: 10),
              ListTile(
                leading: const Icon(
                  Icons.add_photo_alternate_outlined,
                  color: AppTheme.tealMint,
                ),
                title: const Text(
                  'Photo',
                  style: TextStyle(color: Colors.white),
                ),
                subtitle: const Text(
                  'Up to 1.5 MB',
                  style: TextStyle(color: Colors.white70),
                ),
                onTap: () {
                  Navigator.pop(sheetContext);
                  _pickPhoto();
                },
              ),
              ListTile(
                leading: const Icon(
                  Icons.video_library_outlined,
                  color: AppTheme.tealMint,
                ),
                title: const Text(
                  'Video',
                  style: TextStyle(color: Colors.white),
                ),
                subtitle: const Text(
                  'Up to 2 minutes and 10 MB',
                  style: TextStyle(color: Colors.white70),
                ),
                onTap: () {
                  Navigator.pop(sheetContext);
                  _pickVideo();
                },
              ),
            ],
          ),
        ),
      ),
    );
  }

  Future<void> _save() async {
    FocusScope.of(context).unfocus();
    if (!(_formKey.currentState?.validate() ?? false)) return;
    if (_hostelId == null) {
      return _message('Please reopen this hostel and try again.', error: true);
    }

    final lat = double.tryParse(_c['latitude']!.text.trim());
    final lng = double.tryParse(_c['longitude']!.text.trim());
    if (_sectionName == 'location' && (lat == null) != (lng == null)) {
      return _message('Latitude aur longitude dono enter karein.', error: true);
    }
    if (_sectionName == 'location' &&
        _editingBoundary &&
        (_attendanceBoundary.length < 3 || _attendanceBoundary.length > 30)) {
      return _message(
        'Attendance boundary ke liye minimum 3 corners select karein.',
        error: true,
      );
    }
    if (_sectionName == 'safety' &&
        _flag('attendance_system') &&
        _split(_c['attendance_type']!.text).isEmpty) {
      return _message(
        'Select an attendance method or turn off the attendance system.',
        error: true,
      );
    }
    setState(() => _saving = true);
    try {
      final policies = <String, dynamic>{
        ..._policies,
        for (final key in [
          'mess_charges',
          'meal_type',
          'curfew_time',
          'attendance_type',
          'guest_policy',
          'fine_details',
        ])
          key: _c[key]!.text.trim(),
        'meals_per_day': int.tryParse(_c['meals_per_day']!.text.trim()) ?? 0,
        for (final key in [
          'meal_timings',
          'menu_items',
          'payment_methods',
          'cctv_areas',
          'guard_shifts',
        ])
          key: _split(_c[key]!.text),
      };
      final allUpdates = {
        'name': _c['name']!.text.trim(),
        'hostel_type': _type,
        'city': _c['city']!.text.trim(),
        'area': _c['area']!.text.trim(),
        'address': _c['address']!.text.trim(),
        'university': _c['university']!.text.trim(),
        'description': _c['description']!.text.trim(),
        'contact_phone': _c['phone']!.text.trim(),
        'contact_email': _c['email']!.text.trim().toLowerCase(),
        if (_c['floors']!.text.trim().isNotEmpty)
          'floors': int.parse(_c['floors']!.text.trim()),
        if (lat != null) 'latitude': lat,
        if (lng != null) 'longitude': lng,
        'amenities': _facilities.toList()..sort(),
        'facilities': _facilities.toList()..sort(),
        'rules': _split(_c['rules']!.text),
        'mess_info': policies,
        'media': _media,
        'room_types_available': _roomTypes,
      };
      final fields = switch (_sectionName) {
        'location' => ['city', 'area', 'address', 'latitude', 'longitude'],
        'facilities' => ['amenities', 'facilities'],
        'mess' => ['mess_info'],
        'safety' => ['mess_info'],
        'policies' => ['rules', 'mess_info'],
        'photos' => ['media'],
        _ => [
          'name',
          'hostel_type',
          'university',
          'description',
          'contact_phone',
          'contact_email',
        ],
      };
      final updates = <String, dynamic>{
        for (final key in fields)
          if (allUpdates.containsKey(key)) key: allUpdates[key],
      };
      if (updates.containsKey('mess_info')) {
        final keys = switch (_sectionName) {
          'mess' => [
            'mess_included',
            'extra_mess_charges',
            'mess_charges',
            'meals_per_day',
            'meal_type',
            'meal_timings',
            'menu_items',
          ],
          'safety' => [
            'attendance_system',
            'attendance_type',
            'attendance_methods',
            'entry_card_system',
            'cctv_installed',
            'cctv_areas',
            'warden_onsite',
            'guard_shifts',
            'has_curfew',
            'curfew_time',
            'late_entry_allowed',
            'parent_absence_notification',
          ],
          _ => [
            'guest_policy',
            'payment_methods',
            'fine_policy',
            'fine_details',
          ],
        };
        policies['attendance_methods'] = _flag('attendance_system')
            ? _split(_c['attendance_type']!.text)
            : <String>[];
        if (!_flag('attendance_system')) policies['attendance_type'] = 'None';
        updates['mess_info'] = {
          for (final key in keys)
            if (policies.containsKey(key)) key: policies[key],
        };
      }
      if (_sectionName == 'location' && _attendanceBoundary.length >= 3)
        updates['attendance_boundary'] = _attendanceBoundary
            .map((p) => {'latitude': p.latitude, 'longitude': p.longitude})
            .toList();
      await Api().updateOwnerHostel(hostelId: _hostelId!, updates: updates);
      if (!mounted) return;
      Navigator.pop(context, {
        'hostelName': _c['name']!.text.trim(),
        'hostelType': _type,
        'city': _c['city']!.text.trim(),
        'address': _c['address']!.text.trim(),
        'phone': _c['phone']!.text.trim(),
        'email': _c['email']!.text.trim(),
      });
    } catch (error) {
      if (!mounted) return;
      setState(() => _saving = false);
      _message('Could not save changes: $error', error: true);
    }
  }

  @override
  void dispose() {
    for (final controller in _c.values) {
      controller.dispose();
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return ResponsiveShell(
      child: Scaffold(
        backgroundColor: const Color(0xFF023336),
        body: VideoBackground(
          webMaxWidth: WebCentered.page,
          assetPath: 'assets/images/background.mp4',
          overlayOpacity: 0.45,
          child: Column(
            children: [
              _header(),
              Expanded(
                child: _loading
                    ? const Center(
                        child: CircularProgressIndicator(color: AppTheme.teal),
                      )
                    : Form(
                        key: _formKey,
                        child: ListView(
                          keyboardDismissBehavior:
                              ScrollViewKeyboardDismissBehavior.onDrag,
                          padding: const EdgeInsets.fromLTRB(18, 6, 18, 32),
                          children: [..._sectionFields()],
                        ),
                      ),
              ),
              _bottomBar(),
            ],
          ),
        ),
      ),
    );
  }

  String get _sectionName => widget.initialSection;
  static const _sections = <String, (String, IconData, String)>{
    'details': (
      'Basic & Contact Details',
      Icons.apartment_rounded,
      'Name, description, phone and email',
    ),
    'location': (
      'Location & Map',
      Icons.map_outlined,
      'Address, hostel pin and attendance boundary',
    ),
    'rooms': (
      'Floors, Rooms & Beds',
      Icons.bed_outlined,
      'Add floors and rooms; update rent and beds',
    ),
    'facilities': (
      'Shared Facilities',
      Icons.wifi_rounded,
      'Shared services and custom facilities',
    ),
    'mess': (
      'Mess & Food',
      Icons.restaurant_outlined,
      'Meals, charges and menu',
    ),
    'safety': (
      'Safety & Attendance',
      Icons.security_outlined,
      'Security, CCTV and attendance methods',
    ),
    'policies': (
      'Rules & Payments',
      Icons.rule_outlined,
      'Rules, payment methods and fine policy',
    ),
    'photos': (
      'Hostel Photos',
      Icons.photo_library_outlined,
      'Add or remove hostel gallery photos',
    ),
  };
  List<Widget> _sectionFields() {
    switch (_sectionName) {
      case 'location':
        return [
          Container(
            padding: const EdgeInsets.all(16),
            margin: const EdgeInsets.only(top: 18),
            decoration: BoxDecoration(
              color: const Color(0xEB073638),
              borderRadius: BorderRadius.circular(22),
              border: Border.all(color: const Color(0xFF276466)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Row(
                  children: [
                    Icon(Icons.location_on_outlined, color: AppTheme.tealMint),
                    SizedBox(width: 8),
                    Text(
                      'Hostel address',
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 18,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 6),
                const Text(
                  'Your saved address is loaded below.',
                  style: TextStyle(color: Colors.white70, fontSize: 12),
                ),
                const SizedBox(height: 18),
                _field(
                  'city',
                  'City',
                  Icons.location_city_rounded,
                  required: true,
                ),
                _field('area', 'Area / Sector', Icons.map_outlined),
                _field(
                  'address',
                  'Full Address',
                  Icons.location_on_outlined,
                  required: true,
                  lines: 2,
                ),
              ],
            ),
          ),
          const SizedBox(height: 16),
          Container(
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: const Color(0xEB073638),
              borderRadius: BorderRadius.circular(22),
              border: Border.all(color: const Color(0xFF276466)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const Icon(Icons.map_outlined, color: AppTheme.tealMint),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            _c['latitude']!.text.isNotEmpty
                                ? 'Map pin saved'
                                : 'Choose your map pin',
                            style: const TextStyle(
                              color: Colors.white,
                              fontSize: 16,
                              fontWeight: FontWeight.w700,
                            ),
                          ),
                          const SizedBox(height: 4),
                          Text(
                            _attendanceBoundary.length >= 3
                                ? 'Attendance area saved · ${_attendanceBoundary.length} corners'
                                : 'Set your hostel attendance area',
                            style: const TextStyle(
                              color: Colors.white70,
                              fontSize: 12,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                const Text(
                  'Move the hostel pin or adjust its attendance boundary on the map.',
                  style: TextStyle(
                    color: Colors.white70,
                    fontSize: 12,
                    height: 1.4,
                  ),
                ),
                const SizedBox(height: 16),
                _registrationMapButton(),
              ],
            ),
          ),
        ];
      case 'facilities':
        return [
          _section(
            null,
            'Amenities & Facilities',
            'Tap to add or remove facilities',
          ),
          _facilityGrid(),
          _customFacilityButton(),
        ];
      case 'mess':
        return [
          _section(null, 'Mess & Food', 'Meals, charges, timings and menu'),
          _toggle('Mess Included', 'mess_included'),
          _toggle('Extra Mess Charges', 'extra_mess_charges'),
          _field(
            'mess_charges',
            'Mess Charges (PKR)',
            Icons.payments_outlined,
            keyboard: TextInputType.number,
            digits: true,
          ),
          _field(
            'meals_per_day',
            'Meals Per Day',
            Icons.restaurant_outlined,
            keyboard: TextInputType.number,
            digits: true,
          ),
          _field('meal_type', 'Meal Type', Icons.dinner_dining_outlined),
          _field('meal_timings', 'Meal Timings', Icons.schedule_outlined),
          _field(
            'menu_items',
            'Menu Items',
            Icons.menu_book_outlined,
            lines: 2,
          ),
        ];
      case 'safety':
        return [
          _section(
            null,
            'Safety & Operations',
            'Attendance, security, warden and gate controls',
          ),
          for (final item in const [
            ('Attendance System', 'attendance_system'),
            ('Entry Card System', 'entry_card_system'),
            ('CCTV Installed', 'cctv_installed'),
            ('Warden Onsite', 'warden_onsite'),
            ('Hostel Curfew', 'has_curfew'),
            ('Late Entry Allowed', 'late_entry_allowed'),
            ('Notify Guardian on Absence', 'parent_absence_notification'),
          ])
            _toggle(item.$1, item.$2),
          _field('cctv_areas', 'CCTV Areas', Icons.videocam_outlined),
          _field('guard_shifts', 'Guard Shifts', Icons.security_outlined),
          _field('curfew_time', 'Curfew Time', Icons.schedule_rounded),
          if (_flag('attendance_system'))
            _listSelector('attendance_type', 'Attendance methods', const [
              'QR-Based (StayBuddy)',
              'Register-Based',
              'Digital',
              'Biometric',
            ]),
        ];
      case 'policies':
        return [
          _section(
            null,
            'Rules & Payment Policies',
            'Guest, payment, fine and resident rules',
          ),
          _field('guest_policy', 'Guest Policy', Icons.groups_outlined),
          _listSelector('payment_methods', 'Payment methods', const [
            'Cash',
            'Bank Transfer',
            'JazzCash',
            'EasyPaisa',
          ]),
          _toggle('Fine Policy', 'fine_policy'),
          _field(
            'fine_details',
            'Fine Details',
            Icons.receipt_long_outlined,
            lines: 2,
          ),
          _field(
            'rules',
            'Hostel Rules (one per line)',
            Icons.rule_rounded,
            lines: 6,
          ),
        ];
      case 'photos':
        return [
          _section(
            _photosKey,
            'Hostel Photos',
            'Gallery images saved with this hostel',
          ),
          _photos(),
        ];
      default:
        return [
          _section(
            _detailsKey,
            'Basic Information',
            'Hostel identity and public profile',
          ),
          _field(
            'name',
            'Hostel Name',
            Icons.apartment_rounded,
            required: true,
          ),
          _typeSelector(),
          _field(
            'university',
            'Nearby University / Institute',
            Icons.school_outlined,
          ),
          _field(
            'description',
            'Hostel Description',
            Icons.notes_rounded,
            lines: 5,
          ),
          _section(null, 'Contact Details', 'Public hostel phone and email'),
          _field(
            'phone',
            'Hostel Phone',
            Icons.phone_outlined,
            required: true,
            phone: true,
            keyboard: TextInputType.phone,
          ),
          _field(
            'email',
            'Hostel Email',
            Icons.email_outlined,
            required: true,
            keyboard: TextInputType.emailAddress,
            email: true,
          ),

          _section(
            null,
            'Manage your hostel',
            'Open a section to update its saved details',
          ),
          ..._sections.entries
              .where((e) => e.key != 'details')
              .map(
                (entry) => Padding(
                  padding: const EdgeInsets.only(bottom: 10),
                  child: ListTile(
                    tileColor: const Color(0xFF073F42),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(16),
                      side: const BorderSide(color: Color(0xFF215C5E)),
                    ),
                    leading: Icon(entry.value.$2, color: AppTheme.tealMint),
                    title: Text(
                      entry.value.$1,
                      style: const TextStyle(
                        color: Colors.white,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    subtitle: Text(
                      entry.value.$3,
                      style: const TextStyle(
                        color: Colors.white70,
                        fontSize: 11,
                      ),
                    ),
                    trailing: const Icon(
                      Icons.chevron_right,
                      color: Colors.white70,
                    ),
                    onTap: () => _openSection(entry.key),
                  ),
                ),
              ),
          Padding(
            padding: const EdgeInsets.only(bottom: 10),
            child: ListTile(
              tileColor: const Color(0xFF3C2024),
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(16),
                side: const BorderSide(color: Color(0xFF8D4B52)),
              ),
              leading: const Icon(
                Icons.pause_circle_outline_rounded,
                color: Color(0xFFFF9C9C),
              ),
              title: const Text(
                'Deactivate Hostel',
                style: TextStyle(
                  color: Colors.white,
                  fontWeight: FontWeight.w700,
                ),
              ),
              subtitle: const Text(
                'Temporarily disable this hostel listing',
                style: TextStyle(color: Colors.white70, fontSize: 11),
              ),
              trailing: const Icon(Icons.chevron_right, color: Colors.white70),
              onTap: _confirmDeactivate,
            ),
          ),
        ];
    }
  }

  Future<void> _openSection(String section) async {
    if (_hostelId == null) return;
    if (section == 'rooms') {
      try {
        final rows = await Api().getHostelRooms(_hostelId!);
        final user = await AuthStore.getUser();
        if (!mounted) return;
        final saved = await Navigator.push<bool>(
          context,
          MaterialPageRoute(
            builder: (_) => OwnerFloorRoomSetupScreen(
              ownerEmail: user?['email']?.toString() ?? '',
              ownerName: user?['name']?.toString() ?? 'Owner',
              hostelName: _c['name']!.text,
              hostelType: _type,
              city: _c['city']!.text,
              address: _c['address']!.text,
              latitude: double.tryParse(_c['latitude']!.text) ?? 33.6844,
              longitude: double.tryParse(_c['longitude']!.text) ?? 73.0479,
              initialRooms: rows
                  .whereType<Map>()
                  .map((r) => Map<String, dynamic>.from(r))
                  .toList(),
              onSave: (rooms, floors) =>
                  Api().saveOwnerRoomPlan(_hostelId!, rooms, floors),
            ),
          ),
        );
        if (saved == true && mounted) await _load();
      } catch (error) {
        if (mounted) _message('Could not load rooms: $error', error: true);
      }
    } else if (['facilities', 'mess', 'safety', 'policies'].contains(section)) {
      final user = await AuthStore.getUser();
      if (!mounted) return;
      final ownerEmail = user?['email']?.toString() ?? '';
      final ownerName = user?['name']?.toString() ?? 'Owner';
      final roomRows = section == 'facilities'
          ? (await Api().getHostelRooms(_hostelId!))
                .whereType<Map>()
                .map((room) => Map<String, dynamic>.from(room))
                .toList()
          : <Map<String, dynamic>>[];
      if (!mounted) return;
      final edit = OwnerSectionEdit(
        initialData: {
          'facilities': _facilities.toList(),
          'amenities': _facilities.toList(),
          'rooms': roomRows,
          'rules': _split(_c['rules']!.text),
          'mess_info': Map<String, dynamic>.from(_policies),
        },
        onSave: (updates) async {
          final values = Map<String, dynamic>.from(updates);
          final roomAmenities = values.remove('room_amenities');
          if (roomAmenities is List) {
            for (final change in roomAmenities.whereType<Map>()) {
              final id = int.tryParse(change['id']?.toString() ?? '');
              Map<String, dynamic>? room;
              for (final candidate in roomRows) {
                if (candidate['id'].toString() == id.toString()) {
                  room = candidate;
                  break;
                }
              }
              if (id == null || room == null) continue;
              await Api().updateRoom(
                roomId: id,
                roomNumber: room['room_number']?.toString() ?? '',
                floorLabel: room['floor_label']?.toString() ?? '',
                capacity: int.tryParse(room['capacity']?.toString() ?? '') ?? 1,
                availableCapacity:
                    int.tryParse(
                      room['available_capacity']?.toString() ?? '',
                    ) ??
                    1,
                roomType: room['room_type']?.toString() ?? '',
                monthlyRent:
                    int.tryParse(room['monthly_rent']?.toString() ?? '') ?? 0,
                amenities: (change['amenities'] as List? ?? const [])
                    .map((item) => item.toString())
                    .toList(),
                notes: room['notes']?.toString(),
              );
            }
          }
          if (values.isNotEmpty) {
            await Api().updateOwnerHostel(
              hostelId: _hostelId!,
              updates: values,
            );
          }
        },
      );
      final latitude = double.tryParse(_c['latitude']!.text) ?? 33.6844;
      final longitude = double.tryParse(_c['longitude']!.text) ?? 73.0479;
      final floors = int.tryParse(_c['floors']!.text) ?? 1;
      Widget page;
      if (section == 'facilities') {
        page = OwnerStepFacilities(
          edit: edit,
          ownerEmail: ownerEmail,
          ownerName: ownerName,
          hostelName: _c['name']!.text,
          hostelType: _type,
          city: _c['city']!.text,
          address: _c['address']!.text,
          area: _c['area']!.text,
          latitude: latitude,
          longitude: longitude,
          totalFloors: floors,
          totalRooms: _rooms,
          totalCapacity: _beds,
          roomTypes: _roomTypes,
        );
      } else if (section == 'mess') {
        page = OwnerStepMess(
          edit: edit,
          ownerEmail: ownerEmail,
          ownerName: ownerName,
          hostelName: _c['name']!.text,
          hostelType: _type,
          city: _c['city']!.text,
          address: _c['address']!.text,
          area: _c['area']!.text,
          latitude: latitude,
          longitude: longitude,
          totalFloors: floors,
          totalRooms: _rooms,
          totalCapacity: _beds,
          roomTypes: _roomTypes,
          facilities: _facilities.toList(),
        );
      } else if (section == 'safety') {
        page = OwnerStepSafety(
          edit: edit,
          ownerEmail: ownerEmail,
          ownerName: ownerName,
          hostelName: _c['name']!.text,
          hostelType: _type,
          city: _c['city']!.text,
          address: _c['address']!.text,
          area: _c['area']!.text,
          latitude: latitude,
          longitude: longitude,
          totalFloors: floors,
          totalRooms: _rooms,
          totalCapacity: _beds,
          roomTypes: _roomTypes,
          facilities: _facilities.toList(),
          messIncluded: _policies['mess_included'] == true,
          extraMessCharges: _policies['extra_mess_charges'] == true,
          messCharges: _policies['mess_charges']?.toString() ?? '',
          mealsPerDay:
              int.tryParse(_policies['meals_per_day']?.toString() ?? '') ?? 3,
          mealType: _policies['meal_type']?.toString() ?? 'Both',
          mealTimings: _list(
            _policies['meal_timings'],
          ).map((e) => e.toString()).toList(),
          menuItems: _list(
            _policies['menu_items'],
          ).map((e) => e.toString()).toList(),
        );
      } else {
        page = OwnerStepRules(
          edit: edit,
          ownerEmail: ownerEmail,
          ownerName: ownerName,
          hostelName: _c['name']!.text,
          hostelType: _type,
          city: _c['city']!.text,
          address: _c['address']!.text,
          area: _c['area']!.text,
          latitude: latitude,
          longitude: longitude,
          totalFloors: floors,
          totalRooms: _rooms,
          totalCapacity: _beds,
          roomTypes: _roomTypes,
          facilities: _facilities.toList(),
          messIncluded: _policies['mess_included'] == true,
          extraMessCharges: _policies['extra_mess_charges'] == true,
          messCharges: _policies['mess_charges']?.toString() ?? '',
          mealsPerDay:
              int.tryParse(_policies['meals_per_day']?.toString() ?? '') ?? 3,
          mealType: _policies['meal_type']?.toString() ?? 'Both',
          mealTimings: _list(
            _policies['meal_timings'],
          ).map((e) => e.toString()).toList(),
          menuItems: _list(
            _policies['menu_items'],
          ).map((e) => e.toString()).toList(),
          attendanceSystem: _policies['attendance_system'] == true,
          attendanceType: _policies['attendance_type']?.toString() ?? 'None',
          entryCardSystem: _policies['entry_card_system'] == true,
          cctvInstalled: _policies['cctv_installed'] == true,
          cctvAreas: _list(
            _policies['cctv_areas'],
          ).map((e) => e.toString()).toList(),
          wardenOnsite: _policies['warden_onsite'] == true,
          guardShifts: _list(
            _policies['guard_shifts'],
          ).map((e) => e.toString()).toList(),
          hasCurfew: _policies['has_curfew'] == true,
          curfewTime: _policies['curfew_time']?.toString() ?? '',
        );
      }
      final saved = await Navigator.push<bool>(
        context,
        MaterialPageRoute(builder: (_) => page),
      );
      if (saved == true && mounted) await _load();
    } else {
      final saved = await Navigator.push(
        context,
        MaterialPageRoute(
          builder: (_) => HostelProfileEditorScreen(
            hostelId: _hostelId,
            hostelName: _c['name']!.text,
            initialSection: section,
          ),
        ),
      );
      if (saved != null && mounted) await _load();
    }
  }

  Future<void> _confirmDeactivate() async {
    if (_hostelId == null) return;
    final approved = await showDialog<bool>(
      context: context,
      useRootNavigator: false,
      builder: (dialogContext) => AlertDialog(
        backgroundColor: const Color(0xFF082C2F),
        title: const Text(
          'Deactivate this hostel?',
          style: TextStyle(color: Colors.white),
        ),
        content: const Text(
          'The listing will be hidden from new bookings. Existing records remain available.',
          style: TextStyle(color: Colors.white70),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(dialogContext, false),
            child: const Text('Cancel'),
          ),
          ElevatedButton(
            style: ElevatedButton.styleFrom(
              backgroundColor: const Color(0xFFD55353),
              foregroundColor: Colors.white,
              minimumSize: const Size(150, 44),
            ),
            onPressed: () => Navigator.pop(dialogContext, true),
            child: const Text('Deactivate hostel'),
          ),
        ],
      ),
    );
    if (approved != true || !mounted) return;
    try {
      await Api().updateOwnerHostel(
        hostelId: _hostelId!,
        updates: const {'publication_status': 'suspended'},
      );
      if (!mounted) return;
      Navigator.pop(context, {
        'hostelName': _c['name']!.text.trim(),
        'hostelType': _type,
        'city': _c['city']!.text.trim(),
        'address': _c['address']!.text.trim(),
      });
    } catch (error) {
      if (mounted) _message('Could not deactivate hostel: $error', error: true);
    }
  }

  Future<void> _customFacilityButtonAction() async {
    var value = '';
    final facility = await showDialog<String>(
      context: context,
      useRootNavigator: false,
      builder: (context) => AlertDialog(
        title: const Text('Add shared facility'),
        content: TextField(
          maxLength: 100,
          onChanged: (text) => value = text,
          decoration: const InputDecoration(hintText: 'e.g. Rooftop seating'),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('Cancel'),
          ),
          TextButton(
            onPressed: () {
              if (value.trim().isNotEmpty) Navigator.pop(context, value.trim());
            },
            child: const Text('Add'),
          ),
        ],
      ),
    );
    if (facility != null && mounted) setState(() => _facilities.add(facility));
  }

  Widget _listSelector(String key, String title, List<String> choices) {
    final selected = _split(_c[key]!.text).toSet();
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          title,
          style: const TextStyle(
            color: Colors.white,
            fontWeight: FontWeight.bold,
          ),
        ),
        const SizedBox(height: 10),
        Wrap(
          spacing: 8,
          runSpacing: 8,
          children: {...choices, ...selected}
              .map(
                (label) => FilterChip(
                  label: Text(label),
                  selected: selected.contains(label),
                  onSelected: (value) => setState(() {
                    if (value) {
                      selected.add(label);
                    } else {
                      selected.remove(label);
                    }
                    _c[key]!.text = selected.join(', ');
                  }),
                ),
              )
              .toList(),
        ),
        TextButton.icon(
          style: TextButton.styleFrom(foregroundColor: AppTheme.tealMint),
          icon: const Icon(Icons.add),
          label: const Text('Add another method'),
          onPressed: () async {
            var value = '';
            final name = await showDialog<String>(
              context: context,
              useRootNavigator: false,
              builder: (context) => AlertDialog(
                title: Text('Add $title'),
                content: TextField(
                  maxLength: 60,
                  onChanged: (text) => value = text,
                  decoration: const InputDecoration(hintText: 'Method name'),
                ),
                actions: [
                  TextButton(
                    onPressed: () => Navigator.pop(context),
                    child: const Text('Cancel'),
                  ),
                  TextButton(
                    onPressed: () {
                      if (value.trim().isNotEmpty)
                        Navigator.pop(context, value.trim());
                    },
                    child: const Text('Add'),
                  ),
                ],
              ),
            );
            if (name != null && mounted)
              setState(() {
                selected.add(name);
                _c[key]!.text = selected.join(', ');
              });
          },
        ),
        const SizedBox(height: 12),
      ],
    );
  }

  Widget _customFacilityButton() => OutlinedButton.icon(
    onPressed: _customFacilityButtonAction,
    style: OutlinedButton.styleFrom(foregroundColor: AppTheme.tealMint),
    icon: const Icon(Icons.add),
    label: const Text('Add another facility'),
  );

  Widget _header() => Container(
    padding: EdgeInsets.fromLTRB(
      12,
      MediaQuery.paddingOf(context).top + 8,
      18,
      20,
    ),
    decoration: const BoxDecoration(
      gradient: LinearGradient(colors: [Color(0xFF073F42), Color(0xFF0A797B)]),
      borderRadius: BorderRadius.vertical(bottom: Radius.circular(30)),
    ),
    child: Row(
      children: [
        IconButton(
          onPressed: () => Navigator.pop(context),
          icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
        ),
        const SizedBox(width: 4),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                _sections[_sectionName]?.$1 ?? 'Basic & Contact Details',
                style: GoogleFonts.dmSans(
                  color: Colors.white,
                  fontSize: 24,
                  fontWeight: FontWeight.w700,
                ),
              ),
              Text(
                _sections[_sectionName]?.$3 ?? 'Update your hostel details',
                style: GoogleFonts.dmSans(
                  color: Colors.white70,
                  fontSize: 11,
                ),
              ),
            ],
          ),
        ),
      ],
    ),
  );

  Widget _section(Key? key, String title, String subtitle) => Padding(
    key: key,
    padding: const EdgeInsets.only(top: 22, bottom: 11),
    child: Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Container(
          width: 4,
          height: 34,
          decoration: BoxDecoration(
            color: AppTheme.teal,
            borderRadius: BorderRadius.circular(4),
          ),
        ),
        const SizedBox(width: 10),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                title,
                style: GoogleFonts.dmSans(
                  fontSize: 16,
                  fontWeight: FontWeight.w800,
                  color: Colors.white,
                ),
              ),
              Text(
                subtitle,
                style: GoogleFonts.dmSans(fontSize: 10, color: Colors.white70),
              ),
            ],
          ),
        ),
      ],
    ),
  );

  Widget _field(
    String key,
    String label,
    IconData icon, {
    bool required = false,
    bool email = false,
    bool phone = false,
    bool digits = false,
    int lines = 1,
    TextInputType? keyboard,
  }) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          if (_sectionName == 'location' || _sectionName == 'details') ...[
            Text(
              label,
              style: const TextStyle(
                color: Colors.white,
                fontSize: 12,
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: 8),
          ],
          TextFormField(
            controller: _c[key],
            maxLines: lines,
            maxLength: switch (key) {
              'name' => 100,
              'university' => 160,
              'description' => 600,
              'phone' => 13,
              'email' => 120,
              _ => null,
            },
            autovalidateMode: AutovalidateMode.onUserInteraction,
            minLines: (_sectionName == 'location' || _sectionName == 'details')
                ? 1
                : null,
            keyboardType: keyboard,
            inputFormatters: digits
                ? [FilteringTextInputFormatter.digitsOnly]
                : phone
                ? [FilteringTextInputFormatter.allow(RegExp(r'[0-9+\-\s]'))]
                : null,
            validator: (value) {
              final text = value?.trim() ?? '';
              if (required && text.isEmpty) return '$label is required';
              if (key == 'name' && text.isNotEmpty) {
                if (text.length < 3)
                  return 'Hostel name must have at least 3 characters';
                if (!RegExp(
                  r"^[A-Za-z0-9][A-Za-z0-9 &'().,-]*$",
                ).hasMatch(text)) {
                  return 'Use letters, numbers and normal punctuation only';
                }
              }
              if (key == 'university' && text.isNotEmpty && text.length < 3) {
                return 'Enter at least 3 characters';
              }
              if (key == 'description' && text.isNotEmpty && text.length < 20) {
                return 'Description should be at least 20 characters';
              }
              if ((key == 'latitude' || key == 'longitude') &&
                  text.isNotEmpty) {
                final coordinate = double.tryParse(text);
                final limit = key == 'latitude' ? 90 : 180;
                if (coordinate == null ||
                    !coordinate.isFinite ||
                    coordinate.abs() > limit)
                  return 'Enter a valid $label';
              }
              if (email &&
                  text.isNotEmpty &&
                  !RegExp(
                    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$",
                  ).hasMatch(text)) {
                return 'Enter a valid email address';
              }
              if (phone && text.isNotEmpty) {
                final compact = text.replaceAll(RegExp(r'[\s-]'), '');
                if (!RegExp(r'^(?:03\d{9}|\+923\d{9})$').hasMatch(compact)) {
                  return 'Use 03XXXXXXXXX or +923XXXXXXXXX';
                }
              }
              return null;
            },
            decoration: InputDecoration(
              labelText: label,
              floatingLabelBehavior:
                  (_sectionName == 'location' || _sectionName == 'details')
                  ? FloatingLabelBehavior.never
                  : FloatingLabelBehavior.auto,
              floatingLabelStyle: const TextStyle(color: AppTheme.tealMint),
              labelStyle: const TextStyle(color: Color(0xFF425E5E)),
              prefixIcon: Icon(icon, color: AppTheme.teal),
              filled: true,
              fillColor: Colors.white,
              enabledBorder: OutlineInputBorder(
                borderRadius: BorderRadius.circular(16),
                borderSide: BorderSide(color: AppTheme.border),
              ),
              focusedBorder: OutlineInputBorder(
                borderRadius: BorderRadius.circular(16),
                borderSide: const BorderSide(color: AppTheme.teal, width: 1.5),
              ),
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(16),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _typeSelector() => Padding(
    padding: const EdgeInsets.only(bottom: 10),
    child: SegmentedButton<String>(
      style: SegmentedButton.styleFrom(
        backgroundColor: const Color(0xFF073F42),
        foregroundColor: Colors.white,
        selectedBackgroundColor: AppTheme.tealMint,
        selectedForegroundColor: const Color(0xFF023336),
      ),
      segments: const [
        ButtonSegment(value: 'girls', label: Text('Girls Hostel')),
        ButtonSegment(value: 'boys', label: Text('Boys Hostel')),
      ],
      selected: {_type},
      onSelectionChanged: (value) => setState(() => _type = value.first),
    ),
  );

  Widget _registrationMapButton() => ElevatedButton.icon(
    icon: const Icon(Icons.map_outlined),
    label: const Text('Edit location on map'),
    style: ElevatedButton.styleFrom(
      backgroundColor: AppTheme.teal,
      foregroundColor: Colors.white,
      side: const BorderSide(color: AppTheme.tealMint),
      minimumSize: const Size(double.infinity, 50),
    ),
    onPressed: () async {
      if (_hostelId == null || !(_formKey.currentState?.validate() ?? false))
        return;
      final user = await AuthStore.getUser();
      if (!mounted) return;
      await Navigator.push<bool>(
        context,
        MaterialPageRoute(
          builder: (_) => OwnerHostelMapScreen(
            ownerEmail: user?['email']?.toString() ?? '',
            ownerName: user?['name']?.toString() ?? 'Owner',
            hostelName: _c['name']!.text,
            hostelType: _type,
            city: _c['city']!.text,
            area: _c['area']!.text,
            address: _c['address']!.text,
            initialLatitude: double.tryParse(_c['latitude']!.text),
            initialLongitude: double.tryParse(_c['longitude']!.text),
            initialBoundary: _attendanceBoundary
                .map((p) => {'latitude': p.latitude, 'longitude': p.longitude})
                .toList(),
            onSave: (latitude, longitude, boundary) async {
              await Api().updateOwnerHostel(
                hostelId: _hostelId!,
                updates: {
                  'city': _c['city']!.text.trim(),
                  'area': _c['area']!.text.trim(),
                  'address': _c['address']!.text.trim(),
                  'latitude': latitude,
                  'longitude': longitude,
                  'attendance_boundary': boundary,
                },
              );
              if (!mounted) return;
              setState(() {
                _c['latitude']!.text = latitude.toString();
                _c['longitude']!.text = longitude.toString();
                _attendanceBoundary
                  ..clear()
                  ..addAll(
                    boundary.map(
                      (p) => LatLng(p['latitude']!, p['longitude']!),
                    ),
                  );
              });
            },
          ),
        ),
      );
    },
  );

  Widget _locationMap() {
    final latitude = double.tryParse(_c['latitude']!.text.trim());
    final longitude = double.tryParse(_c['longitude']!.text.trim());
    final center = _attendanceBoundary.isNotEmpty
        ? _attendanceBoundary.first
        : LatLng(latitude ?? 33.6844, longitude ?? 73.0479);
    final pin = latitude != null && longitude != null
        ? LatLng(latitude, longitude)
        : center;

    return Container(
      margin: const EdgeInsets.only(bottom: 12),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: AppTheme.border),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        children: [
          SizedBox(
            height: 285,
            child: FlutterMap(
              options: MapOptions(
                initialCenter: center,
                initialZoom: 17,
                onTap: (_, point) {
                  setState(() {
                    if (_editingBoundary) {
                      if (_attendanceBoundary.length < 30)
                        _attendanceBoundary.add(point);
                    } else {
                      _c['latitude']!.text = point.latitude.toStringAsFixed(8);
                      _c['longitude']!.text = point.longitude.toStringAsFixed(
                        8,
                      );
                    }
                  });
                },
              ),
              children: [
                TileLayer(
                  urlTemplate: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
                  userAgentPackageName: 'com.staybuddy.app',
                ),
                if (_attendanceBoundary.length >= 3)
                  PolygonLayer(
                    polygons: [
                      Polygon(
                        points: _attendanceBoundary,
                        color: AppTheme.teal.withOpacity(.20),
                        borderColor: const Color(0xFFFFA640),
                        borderStrokeWidth: 3,
                      ),
                    ],
                  ),
                MarkerLayer(
                  markers: [
                    Marker(
                      point: pin,
                      width: 46,
                      height: 46,
                      child: Container(
                        decoration: BoxDecoration(
                          color: AppTheme.teal,
                          shape: BoxShape.circle,
                          border: Border.all(color: Colors.white, width: 3),
                        ),
                        child: const Icon(
                          Icons.apartment_rounded,
                          color: Colors.white,
                          size: 23,
                        ),
                      ),
                    ),
                    ..._attendanceBoundary.map(
                      (point) => Marker(
                        point: point,
                        width: 16,
                        height: 16,
                        child: Container(
                          decoration: BoxDecoration(
                            color: const Color(0xFFFFA640),
                            shape: BoxShape.circle,
                            border: Border.all(color: Colors.white, width: 2),
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
          Padding(
            padding: const EdgeInsets.all(12),
            child: Column(
              children: [
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        _editingBoundary
                            ? 'Tap around building, gate and entrance (minimum 3 corners).'
                            : '${_attendanceBoundary.length} boundary corners saved',
                        style: GoogleFonts.dmSans(
                          fontSize: 11,
                          color: AppTheme.textMuted,
                        ),
                      ),
                    ),
                    Switch.adaptive(
                      value: _editingBoundary,
                      activeColor: AppTheme.teal,
                      onChanged: (value) =>
                          setState(() => _editingBoundary = value),
                    ),
                  ],
                ),
                if (_editingBoundary)
                  Row(
                    children: [
                      Expanded(
                        child: OutlinedButton.icon(
                          onPressed: _attendanceBoundary.isEmpty
                              ? null
                              : () => setState(
                                  () => _attendanceBoundary.removeLast(),
                                ),
                          icon: const Icon(Icons.undo_rounded),
                          label: const Text('Undo corner'),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: OutlinedButton.icon(
                          onPressed: () =>
                              setState(() => _attendanceBoundary.clear()),
                          icon: const Icon(Icons.refresh_rounded),
                          label: const Text('Redraw'),
                        ),
                      ),
                    ],
                  ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _summary() => Container(
    margin: const EdgeInsets.only(bottom: 10),
    padding: const EdgeInsets.all(15),
    decoration: BoxDecoration(
      color: const Color(0xFFE9F4F2),
      borderRadius: BorderRadius.circular(17),
      border: Border.all(color: AppTheme.teal.withOpacity(.2)),
    ),
    child: Row(
      mainAxisAlignment: MainAxisAlignment.spaceAround,
      children: [
        _metric('$_rooms', 'Rooms'),
        _metric('$_beds', 'Beds'),
        _metric('$_available', 'Available'),
      ],
    ),
  );

  Widget _metric(String value, String label) => Column(
    children: [
      Text(
        value,
        style: GoogleFonts.dmSans(
          color: AppTheme.teal,
          fontSize: 20,
          fontWeight: FontWeight.w800,
        ),
      ),
      Text(
        label,
        style: GoogleFonts.dmSans(color: AppTheme.textMuted, fontSize: 10),
      ),
    ],
  );

  Widget _roomTypeSummary() => Container(
    width: double.infinity,
    margin: const EdgeInsets.only(bottom: 8),
    padding: const EdgeInsets.all(13),
    decoration: BoxDecoration(
      color: Colors.white,
      borderRadius: BorderRadius.circular(16),
      border: Border.all(color: AppTheme.border),
    ),
    child: Wrap(
      spacing: 6,
      runSpacing: 6,
      children: _roomTypes.map((room) {
        final label = room['type'] ?? room['room_type'] ?? 'Room type';
        final rent = room['rent'] ?? room['price'] ?? room['monthly_rent'];
        return Chip(
          label: Text(rent == null ? '$label' : '$label · ${formatPkr(rent)}'),
        );
      }).toList(),
    ),
  );

  Widget _facilityGrid() => Wrap(
    spacing: 7,
    runSpacing: 7,
    children: {..._facilityChoices, ..._facilities}.map((name) {
      final selected = _facilities.contains(name);
      return FilterChip(
        selected: selected,
        label: Text(name),
        avatar: Icon(
          selected
              ? Icons.check_circle_rounded
              : Icons.add_circle_outline_rounded,
        ),
        onSelected: (value) => setState(
          () => value ? _facilities.add(name) : _facilities.remove(name),
        ),
        selectedColor: AppTheme.teal.withOpacity(.16),
      );
    }).toList(),
  );

  Widget _toggle(String title, String key) => Container(
    margin: const EdgeInsets.only(bottom: 9),
    decoration: BoxDecoration(
      color: Colors.white,
      borderRadius: BorderRadius.circular(15),
      border: Border.all(color: AppTheme.border),
    ),
    child: SwitchListTile.adaptive(
      title: Text(
        title,
        style: GoogleFonts.dmSans(fontWeight: FontWeight.w700, fontSize: 13),
      ),
      value: _flag(key),
      activeColor: AppTheme.teal,
      onChanged: (value) => setState(() => _policies[key] = value),
    ),
  );

  Widget _photos() => Column(
    children: [
      if (_media.isEmpty)
        Container(
          width: double.infinity,
          padding: const EdgeInsets.all(20),
          decoration: BoxDecoration(
            color: Colors.white,
            borderRadius: BorderRadius.circular(16),
            border: Border.all(color: AppTheme.border),
          ),
          child: const Text(
            'No hostel photos or videos saved yet.',
            textAlign: TextAlign.center,
          ),
        ),
      ..._media.asMap().entries.map(
        (entry) => Card(
          margin: const EdgeInsets.only(bottom: 8),
          child: ListTile(
            onTap: () => _openMedia(entry.value),
            leading: _preview(entry.value),
            title: Text(entry.value['name']?.toString() ?? 'Hostel media'),
            subtitle: Text(
              entry.value['type'] == 'video'
                  ? 'Video · tap to play'
                  : 'Photo · tap to view',
            ),
            trailing: IconButton(
              icon: const Icon(Icons.delete_outline_rounded, color: Colors.red),
              onPressed: () => setState(() => _media.removeAt(entry.key)),
            ),
          ),
        ),
      ),
      const SizedBox(height: 4),
      SizedBox(
        width: double.infinity,
        child: OutlinedButton.icon(
          onPressed: _showAddMediaOptions,
          style: OutlinedButton.styleFrom(
            foregroundColor: AppTheme.tealMint,
            side: const BorderSide(color: AppTheme.tealMint),
            minimumSize: const Size(double.infinity, 48),
          ),
          icon: const Icon(Icons.perm_media_outlined),
          label: const Text('Add photo or video'),
        ),
      ),
    ],
  );

  Widget _preview(Map<String, dynamic> item) {
    if (item['type']?.toString() == 'video') {
      return const CircleAvatar(child: Icon(Icons.play_circle_fill_rounded));
    }
    final data = item['data_url']?.toString() ?? '';
    if (data.contains(',')) {
      try {
        return ClipRRect(
          borderRadius: BorderRadius.circular(9),
          child: Image.memory(
            base64Decode(data.split(',').last),
            width: 48,
            height: 48,
            fit: BoxFit.cover,
          ),
        );
      } catch (_) {}
    }
    return const CircleAvatar(child: Icon(Icons.image_outlined));
  }

  void _openMedia(Map<String, dynamic> item) {
    final data = item['data_url']?.toString() ?? '';
    if (!data.contains(',')) return;
    if (item['type']?.toString() == 'video') {
      Navigator.push(
        context,
        MaterialPageRoute(
          builder: (_) => _HostelVideoViewer(
            name: item['name']?.toString() ?? 'Hostel video',
            dataUrl: data,
          ),
        ),
      );
      return;
    }
    showDialog(
      context: context,
      useRootNavigator: false,
      builder: (context) => Dialog(
        backgroundColor: Colors.black,
        insetPadding: const EdgeInsets.all(14),
        child: Stack(
          children: [
            InteractiveViewer(
              child: Image.memory(
                base64Decode(data.split(',').last),
                fit: BoxFit.contain,
              ),
            ),
            Positioned(
              right: 4,
              top: 4,
              child: IconButton(
                onPressed: () => Navigator.pop(context),
                icon: const Icon(Icons.close, color: Colors.white),
              ),
            ),
          ],
        ),
      ),
    );
  }

  // 10.29: on web there is no bar or outline; the button sits centred at the
  // same size as the other portals' save buttons, inside the info window.
  Widget _bottomBar() => SafeArea(
    top: false,
    child: Container(
      padding: const EdgeInsets.fromLTRB(18, 10, 18, 12),
      decoration: ResponsiveShell.isWebPreview(context)
          ? null
          : BoxDecoration(
              color: const Color(0xFF023336),
              border: Border(top: BorderSide(color: AppTheme.border)),
            ),
      alignment: Alignment.center,
      child: SizedBox(
        height: 50,
        width: ResponsiveShell.isWebPreview(context) ? 520 : double.infinity,
        child: ElevatedButton.icon(
          onPressed: _loading || _saving ? null : _save,
          icon: _saving
              ? const SizedBox(
                  width: 20,
                  height: 20,
                  child: CircularProgressIndicator(
                    strokeWidth: 2,
                    color: Colors.white,
                  ),
                )
              : const Icon(Icons.cloud_done_outlined),
          label: Text(_saving ? 'Saving...' : 'Save changes'),
          style: ElevatedButton.styleFrom(
            backgroundColor: AppTheme.teal,
            foregroundColor: Colors.white,
            elevation: 0,
            side: BorderSide.none,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(16),
            ),
          ),
        ),
      ),
    ),
  );

  void _message(String text, {bool error = false}) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(
        SnackBar(
          content: Text(text),
          backgroundColor: error ? Colors.red.shade700 : AppTheme.teal,
        ),
      );
  }
}

class _HostelVideoViewer extends StatefulWidget {
  final String name;
  final String dataUrl;
  const _HostelVideoViewer({required this.name, required this.dataUrl});

  @override
  State<_HostelVideoViewer> createState() => _HostelVideoViewerState();
}

class _HostelVideoViewerState extends State<_HostelVideoViewer> {
  late final VideoPlayerController _controller;
  String? _error;

  @override
  void initState() {
    super.initState();
    _controller = VideoPlayerController.networkUrl(Uri.parse(widget.dataUrl));
    _controller
        .initialize()
        .then((_) {
          if (mounted) setState(() {});
        })
        .catchError((_) {
          if (mounted)
            setState(
              () => _error = 'Video could not be played on this device.',
            );
        });
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    backgroundColor: Colors.black,
    appBar: AppBar(
      backgroundColor: Colors.black,
      foregroundColor: Colors.white,
      title: Text(widget.name),
    ),
    body: Center(
      child: _error != null
          ? Text(
              _error!,
              style: const TextStyle(color: Colors.white70),
              textAlign: TextAlign.center,
            )
          : !_controller.value.isInitialized
          ? const CircularProgressIndicator(color: AppTheme.tealMint)
          : AspectRatio(
              aspectRatio: _controller.value.aspectRatio,
              child: Stack(
                alignment: Alignment.center,
                children: [
                  VideoPlayer(_controller),
                  IconButton.filled(
                    onPressed: () => setState(
                      () => _controller.value.isPlaying
                          ? _controller.pause()
                          : _controller.play(),
                    ),
                    icon: Icon(
                      _controller.value.isPlaying
                          ? Icons.pause_rounded
                          : Icons.play_arrow_rounded,
                    ),
                  ),
                ],
              ),
            ),
    ),
  );
}
