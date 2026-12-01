import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../../api.dart';
import '../../services/location_service.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import '../../widgets/voice_input_sheet.dart';
import '../hostel_detail_screen.dart';
import 'compare_screen.dart';
import 'favourites_screen.dart';
import 'hostel_card.dart';

/// Search filters shared by the list search, presets and live counts.
class SearchFilters {
  num? minPrice;
  num? maxPrice;
  String? hostelType; // girls | boys
  String? roomType; // single | double | dorm
  Set<String> amenities;
  String sort; // recommended | distance | price | rating

  SearchFilters({this.minPrice, this.maxPrice, this.hostelType, this.roomType, Set<String>? amenities, this.sort = 'recommended'}) : amenities = amenities ?? {};

  SearchFilters copy() => SearchFilters(minPrice: minPrice, maxPrice: maxPrice, hostelType: hostelType, roomType: roomType, amenities: {...amenities}, sort: sort);

  Map<String, dynamic> toJson() => {
        'min_price': minPrice,
        'max_price': maxPrice,
        'hostel_type': hostelType,
        'room_type': roomType,
        'amenities': amenities.toList(),
        'sort': sort,
      };

  factory SearchFilters.fromJson(Map<String, dynamic> j) => SearchFilters(
        minPrice: j['min_price'] as num?,
        maxPrice: j['max_price'] as num?,
        hostelType: j['hostel_type'] as String?,
        roomType: j['room_type'] as String?,
        amenities: {...((j['amenities'] as List?) ?? const []).map((e) => e.toString())},
        sort: (j['sort'] as String?) ?? 'recommended',
      );

  int get activeCount => [minPrice, maxPrice, hostelType, roomType].where((e) => e != null).length + amenities.length;
}

enum SearchMode { nearby, university, city, text }

/// A university campus with its exact location.
class _Campus {
  final String name;
  final String city;
  final double lat;
  final double lng;
  final List<String> match;
  const _Campus(this.name, this.city, this.lat, this.lng, this.match);

  static const _otherCities = ['lahore', 'karachi', 'peshawar', 'rawalpindi', 'multan', 'faisalabad', 'quetta', 'chiniot'];

  bool matches(String text) {
    final t = text.toLowerCase();
    // "FAST-NUCES Lahore" must not match the Islamabad campus.
    final own = city.toLowerCase();
    if (_otherCities.any((c) => c != own && t.contains(c))) return false;
    return match.any(t.contains);
  }
}

/// UC1-UC6 + UC10: list-based hostel search with GPS (offline cache, auto
/// radius expansion, manual location correction), university quick cards,
/// recent searches, availability alerts, live filters with presets, AI match
/// badges and voice search.
class StudentSearchScreen extends StatefulWidget {
  final String? initialUniversity;
  const StudentSearchScreen({super.key, this.initialUniversity});

  @override
  State<StudentSearchScreen> createState() => _StudentSearchScreenState();
}

class _StudentSearchScreenState extends State<StudentSearchScreen> {
  static const _cacheKey = 'student_search_cache_v1';
  static const _presetKey = 'student_filter_presets_v1';
  static const _amenityOptions = ['wifi', 'laundry', 'security guard', 'generator', 'mess', 'study room', 'cctv', 'air conditioning'];
  static const _cityPresets = <String, List<double>>{
    'Islamabad (FAST H-11)': [33.6560, 72.9876],
    'Islamabad (NUST H-12)': [33.6425, 72.9898],
    'Lahore (Johar Town)': [31.4697, 74.2728],
    'Lahore (FAST-NUCES)': [31.4815, 74.3030],
    'Rawalpindi (Saddar)': [33.5973, 73.0479],
    'Karachi (Gulshan)': [24.9180, 67.0971],
  };

  /// Campus locations. Choosing one of these searches around the campus
  /// itself (hostels sorted by distance from it), wherever the student is.
  /// `match` words are compared with the university names owners entered.
  static const _campuses = <_Campus>[
    _Campus('FAST-NUCES Islamabad (H-11/4)', 'Islamabad', 33.6561, 72.9875, ['fast', 'nuces']),
    _Campus('NUST (H-12)', 'Islamabad', 33.6425, 72.9898, ['nust']),
    _Campus('COMSATS Islamabad (Park Road)', 'Islamabad', 33.6518, 73.1566, ['comsats']),
    _Campus('Quaid-i-Azam University', 'Islamabad', 33.7470, 73.1385, ['quaid', 'qau']),
    _Campus('International Islamic University (H-10)', 'Islamabad', 33.6597, 73.0236, ['islamic', 'iiu']),
    _Campus('Air University (E-9)', 'Islamabad', 33.7139, 73.0253, ['air university']),
    _Campus('Bahria University (E-8)', 'Islamabad', 33.7155, 73.0325, ['bahria']),
  ];

  /// Radius used around a chosen campus or place.
  static const _placeRadiusKm = 10.0;

  final _api = Api();
  final _searchCtrl = TextEditingController();

  SearchMode _mode = SearchMode.nearby;
  SearchFilters _filters = SearchFilters();
  double? _lat;
  double? _lng;
  String _locationLabel = 'Locating…';
  bool _manualLocation = false;
  double _radiusKm = 5;
  bool _radiusExpanded = false;
  String? _university;
  String? _city;

  bool _loading = true;
  bool _offline = false;
  DateTime? _cachedAt;
  String? _error;
  List<Map<String, dynamic>> _results = [];
  Map<int, Map<String, dynamic>> _scores = {};
  final Set<int> _compare = {};

  List<Map<String, dynamic>> _universities = [];
  List<Map<String, dynamic>> _recent = [];

  @override
  void initState() {
    super.initState();
    _university = widget.initialUniversity;
    if (_university != null) _mode = SearchMode.university;
    _bootstrap();
  }

  @override
  void dispose() {
    _searchCtrl.dispose();
    super.dispose();
  }

  Future<void> _bootstrap() async {
    unawaited(_loadSideData());
    unawaited(FavouriteStore.instance.load().then((_) => mounted ? setState(() {}) : null).catchError((_) {}));
    if (_mode == SearchMode.nearby) {
      await _locate();
    }
    await _search(record: false);
  }

  Future<void> _loadSideData() async {
    try {
      final results = await Future.wait([_api.popularUniversities(), _api.searchHistory()]);
      if (!mounted) return;
      setState(() {
        _universities = results[0];
        _recent = results[1].where((s) => (s['query_text'] ?? '').toString().trim().isNotEmpty).take(8).toList();
      });
    } catch (_) {}
  }

  Future<void> _locate() async {
    setState(() => _locationLabel = 'Locating…');
    try {
      final pos = await LocationService.getCurrentPosition().timeout(const Duration(seconds: 12));
      if (!mounted) return;
      if (pos != null) {
        setState(() {
          _lat = pos.latitude;
          _lng = pos.longitude;
          _manualLocation = false;
          _locationLabel = 'Your current location';
        });
        return;
      }
    } catch (_) {}
    if (!mounted) return;
    // GPS unavailable: fall back to a sensible campus default the student can correct.
    final fallback = _cityPresets.entries.first;
    setState(() {
      _lat = fallback.value[0];
      _lng = fallback.value[1];
      _manualLocation = true;
      _locationLabel = '${fallback.key} (GPS unavailable)';
    });
  }

  // ---- searching ------------------------------------------------------------

  /// The campus for a university name, if we know where it is.
  static _Campus? _campusFor(String? name) {
    if (name == null || name.trim().isEmpty) return null;
    for (final c in _campuses) {
      if (c.name == name || c.matches(name)) return c;
    }
    return null;
  }

  /// Where distances are measured from: the student's (or chosen) location in
  /// "Near me" mode, or the campus itself in university mode.
  (double, double)? get _center {
    if (_mode == SearchMode.nearby && _lat != null && _lng != null) return (_lat!, _lng!);
    if (_mode == SearchMode.university) {
      final c = _campusFor(_university);
      if (c != null) return (c.lat, c.lng);
    }
    return null;
  }

  /// True when the university search is centred on a known campus location.
  bool get _campusSearch => _mode == SearchMode.university && _campusFor(_university) != null;

  Future<List<Map<String, dynamic>>> _query(SearchFilters f, {double? radius}) {
    final text = _searchCtrl.text.trim();
    final center = _center;
    return _api.searchHostels(
      latitude: center?.$1,
      longitude: center?.$2,
      radiusKm: radius ?? (_campusSearch ? _placeRadiusKm : _radiusKm),
      // With a campus location, search by distance from the campus instead of
      // the university name owners typed (so nearby hostels aren't missed).
      university: _mode == SearchMode.university && !_campusSearch ? _university : null,
      city: _mode == SearchMode.city ? _city : null,
      searchText: _mode == SearchMode.text && text.isNotEmpty ? text : null,
      minPrice: f.minPrice,
      maxPrice: f.maxPrice,
      hostelType: f.hostelType,
      roomType: f.roomType,
      amenities: f.amenities.toList(),
      sort: f.sort == 'distance' && center == null ? 'recommended' : f.sort,
    );
  }

  /// Clears every filter, the chosen place/university/city and the search
  /// text, and goes back to hostels near the student's current location.
  Future<void> _resetAll() async {
    setState(() {
      _filters = SearchFilters();
      _searchCtrl.clear();
      _university = null;
      _city = null;
      _mode = SearchMode.nearby;
      _radiusKm = 5;
    });
    await _locate();
    await _search(record: false);
    if (mounted) showSnack(context, 'All filters cleared');
  }

  bool get _hasAnythingToReset =>
      _filters.activeCount > 0 ||
      _filters.sort != 'recommended' ||
      _mode != SearchMode.nearby ||
      (_manualLocation && !_locationLabel.endsWith('(GPS unavailable)')) ||
      _searchCtrl.text.trim().isNotEmpty ||
      _university != null ||
      _city != null;

  Future<void> _search({bool record = true}) async {
    setState(() {
      _loading = true;
      _error = null;
      _radiusExpanded = false;
    });
    try {
      var rows = await _query(_filters);
      if (rows.isEmpty && _mode == SearchMode.nearby && _radiusKm < 10) {
        rows = await _query(_filters, radius: 10);
        if (rows.isNotEmpty) _radiusExpanded = true;
      } else if (rows.isEmpty && _campusSearch) {
        rows = await _query(_filters, radius: 20);
        if (rows.isNotEmpty) _radiusExpanded = true;
      }
      Map<int, Map<String, dynamic>> scores = {};
      try {
        final ids = rows.map((h) => asInt(h['id'])).whereType<int>().toList();
        final center = _center;
        if (ids.isNotEmpty) scores = await _api.matchScores(ids, latitude: center?.$1, longitude: center?.$2);
      } catch (_) {}
      if (_filters.sort == 'recommended' && scores.isNotEmpty) {
        rows.sort((a, b) => (asInt(scores[asInt(b['id'])]?['match_percent']) ?? 0).compareTo(asInt(scores[asInt(a['id'])]?['match_percent']) ?? 0));
      }
      if (!mounted) return;
      setState(() {
        _results = rows;
        _scores = scores;
        _offline = false;
        _loading = false;
      });
      unawaited(_writeCache(rows, scores));
      if (record) unawaited(_api.saveSearchHistory(_describeQuery(), {..._filters.toJson(), 'mode': _mode.name, 'university': _university, 'city': _city}, rows.length));
    } catch (e) {
      final cached = await _readCache();
      if (!mounted) return;
      setState(() {
        _loading = false;
        if (cached != null) {
          _results = cached.$1;
          _scores = cached.$2;
          _cachedAt = cached.$3;
          _offline = true;
        } else {
          _error = errorText(e);
        }
      });
    }
  }

  String _describeQuery() {
    switch (_mode) {
      case SearchMode.nearby:
        return 'Near ${_locationLabel.replaceAll(' (GPS unavailable)', '')}';
      case SearchMode.university:
        return 'Near ${_university ?? 'university'}';
      case SearchMode.city:
        return 'In ${_city ?? 'city'}';
      case SearchMode.text:
        return _searchCtrl.text.trim();
    }
  }

  Future<void> _writeCache(List<Map<String, dynamic>> rows, Map<int, Map<String, dynamic>> scores) async {
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(
        _cacheKey,
        jsonEncode({'at': DateTime.now().toIso8601String(), 'rows': rows, 'scores': scores.map((k, v) => MapEntry('$k', v))}),
      );
    } catch (_) {}
  }

  Future<(List<Map<String, dynamic>>, Map<int, Map<String, dynamic>>, DateTime?)?> _readCache() async {
    try {
      final prefs = await SharedPreferences.getInstance();
      final raw = prefs.getString(_cacheKey);
      if (raw == null) return null;
      final data = jsonDecode(raw) as Map<String, dynamic>;
      final rows = _api.listOf(data['rows']);
      final scores = <int, Map<String, dynamic>>{};
      (data['scores'] as Map? ?? {}).forEach((k, v) {
        final id = int.tryParse('$k');
        if (id != null && v is Map) scores[id] = Map<String, dynamic>.from(v);
      });
      return (rows, scores, DateTime.tryParse('${data['at']}'));
    } catch (_) {
      return null;
    }
  }

  // ---- location correction (UC1) ----------------------------------------------

  Future<void> _correctLocation() async {
    final choice = await showFeatureSheet<(String, double, double)>(
      context: context,
      backgroundColor: FX.sheet,
      isScrollControlled: true,
      shape: const RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(24))),
      builder: (ctx) {
        final latCtrl = TextEditingController();
        final lngCtrl = TextEditingController();
        return Padding(
          padding: EdgeInsets.fromLTRB(20, 16, 20, 20 + MediaQuery.of(ctx).viewInsets.bottom),
          child: SingleChildScrollView(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text('Search near a place', style: GoogleFonts.dmSans(fontSize: 18, fontWeight: FontWeight.w800)),
              Text('Use your current location, or pick a campus or area. Hostels are then shown by distance from that place, wherever you are now.',
                  style: GoogleFonts.dmSans(color: FX.sub)),
              const SizedBox(height: 10),
              ListTile(
                leading: const Icon(Icons.my_location_rounded, color: FX.accent),
                title: const Text('My current location (GPS)'),
                onTap: () => Navigator.pop(ctx, ('gps', 0.0, 0.0)),
              ),
              Padding(
                padding: const EdgeInsets.fromLTRB(4, 8, 4, 0),
                child: Text('University campuses', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700, color: FX.sub)),
              ),
              ..._campuses.map((c) => ListTile(
                    leading: const Icon(Icons.school_outlined, color: FX.accent),
                    title: Text(c.name),
                    subtitle: Text(c.city),
                    onTap: () => Navigator.pop(ctx, (c.name, c.lat, c.lng)),
                  )),
              Padding(
                padding: const EdgeInsets.fromLTRB(4, 8, 4, 0),
                child: Text('Areas', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700, color: FX.sub)),
              ),
              ..._cityPresets.entries.map((e) => ListTile(
                    leading: const Icon(Icons.place_outlined),
                    title: Text(e.key),
                    onTap: () => Navigator.pop(ctx, (e.key, e.value[0], e.value[1])),
                  )),
              const Divider(),
              Text('Or enter coordinates', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
              Row(children: [
                Expanded(child: TextField(controller: latCtrl, decoration: const InputDecoration(labelText: 'Latitude'), keyboardType: const TextInputType.numberWithOptions(decimal: true, signed: true))),
                const SizedBox(width: 10),
                Expanded(child: TextField(controller: lngCtrl, decoration: const InputDecoration(labelText: 'Longitude'), keyboardType: const TextInputType.numberWithOptions(decimal: true, signed: true))),
              ]),
              const SizedBox(height: 10),
              FilledButton(
                style: FilledButton.styleFrom(backgroundColor: FX.button),
                onPressed: () {
                  final la = double.tryParse(latCtrl.text.trim());
                  final lo = double.tryParse(lngCtrl.text.trim());
                  if (la == null || lo == null || la.abs() > 90 || lo.abs() > 180) return;
                  Navigator.pop(ctx, ('Custom location', la, lo));
                },
                child: const Text('Use these coordinates'),
              ),
            ]),
          ),
        );
      },
    );
    if (choice == null) return;
    if (choice.$1 == 'gps') {
      await _locate();
    } else {
      setState(() {
        _lat = choice.$2;
        _lng = choice.$3;
        _manualLocation = true;
        _locationLabel = choice.$1;
      });
    }
    setState(() {
      _mode = SearchMode.nearby;
      // A chosen campus/area: wider circle, nearest first.
      _radiusKm = _manualLocation ? _placeRadiusKm : 5;
      if (_manualLocation && _filters.sort == 'recommended') _filters.sort = 'distance';
    });
    await _search();
  }

  // ---- voice (UC6) --------------------------------------------------------------

  Future<void> _voiceSearch() async {
    final transcript = await showVoiceInputSheet(context);
    if (transcript == null || !mounted) return;
    try {
      final parsed = await _api.voiceSearch(transcript);
      final f = Map<String, dynamic>.from(parsed['filters'] as Map? ?? {});
      final next = _filters.copy();
      if (f['max_price'] != null) next.maxPrice = asDouble(f['max_price']);
      if (f['room_type'] != null) next.roomType = f['room_type'].toString();
      if (f['hostel_type'] != null) next.hostelType = f['hostel_type'].toString();
      if (f['amenities'] is List) {
        const map = {'wifi': 'wifi', 'laundry': 'laundry', 'security': 'security guard', 'generator': 'generator', 'mess': 'mess', 'air_conditioning': 'air conditioning'};
        next.amenities = {...(f['amenities'] as List).map((a) => map[a.toString()] ?? a.toString())};
      }
      setState(() {
        _filters = next;
        _searchCtrl.text = transcript;
        if (f['university'] != null) {
          _mode = SearchMode.university;
          _university = f['university'].toString();
        } else if (f['city'] != null) {
          _mode = SearchMode.city;
          _city = f['city'].toString();
        } else if (f['radius_km'] != null) {
          _mode = SearchMode.nearby;
          _radiusKm = asDouble(f['radius_km']) ?? 5;
        }
      });
      final questions = (parsed['clarification_questions'] as List?)?.map((e) => e.toString()).toList() ?? const [];
      await _search();
      if (mounted && questions.isNotEmpty && _results.length < 2) showSnack(context, questions.first);
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
    }
  }

  // ---- filters (UC3/UC4) ---------------------------------------------------------

  Future<void> _openFilters() async {
    final draft = _filters.copy();
    final applied = await showFeatureSheet<SearchFilters>(
      context: context,
      isScrollControlled: true,
      backgroundColor: FX.sheet,
      shape: const RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(24))),
      builder: (_) => _FilterSheet(initial: draft, amenityOptions: _amenityOptions, countFor: (f) async => (await _query(f)).length),
    );
    if (applied == null) return;
    setState(() => _filters = applied);
    await _search();
  }

  Future<List<Map<String, dynamic>>> _readPresets() async {
    final prefs = await SharedPreferences.getInstance();
    final raw = prefs.getString(_presetKey);
    if (raw == null) return [];
    return _api.listOf(jsonDecode(raw));
  }

  Future<void> _savePreset() async {
    final name = await promptText(context, title: 'Save filter preset', hint: 'e.g. Budget near FAST', maxLines: 1);
    if (name == null) return;
    final presets = await _readPresets();
    presets.removeWhere((p) => p['name'] == name);
    presets.insert(0, {'name': name, 'filters': _filters.toJson()});
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_presetKey, jsonEncode(presets.take(10).toList()));
    if (mounted) showSnack(context, 'Preset "$name" saved');
  }

  Future<void> _loadPreset() async {
    final presets = await _readPresets();
    if (!mounted) return;
    if (presets.isEmpty) {
      showSnack(context, 'No saved presets yet. Set filters and tap Save preset.');
      return;
    }
    final chosen = await showFeatureSheet<Map<String, dynamic>>(
      context: context,
      backgroundColor: FX.sheet,
      builder: (ctx) => ListView(
        shrinkWrap: true,
        padding: const EdgeInsets.all(12),
        children: [
          Padding(padding: const EdgeInsets.all(8), child: Text('Saved presets', style: GoogleFonts.dmSans(fontSize: 17, fontWeight: FontWeight.w800))),
          ...presets.map((p) => ListTile(
                leading: const Icon(Icons.bookmark_rounded, color: FX.accent),
                title: Text('${p['name']}'),
                subtitle: Text(_summary(SearchFilters.fromJson(Map<String, dynamic>.from(p['filters'] as Map)))),
                onTap: () => Navigator.pop(ctx, p),
                trailing: IconButton(
                  icon: const Icon(Icons.delete_outline),
                  onPressed: () async {
                    presets.remove(p);
                    final prefs = await SharedPreferences.getInstance();
                    await prefs.setString(_presetKey, jsonEncode(presets));
                    if (ctx.mounted) Navigator.pop(ctx);
                  },
                ),
              )),
        ],
      ),
    );
    if (chosen == null) return;
    setState(() => _filters = SearchFilters.fromJson(Map<String, dynamic>.from(chosen['filters'] as Map)));
    await _search();
  }

  String _summary(SearchFilters f) {
    final parts = <String>[
      if (f.minPrice != null || f.maxPrice != null) 'PKR ${f.minPrice?.round() ?? 0}-${f.maxPrice?.round() ?? '∞'}',
      if (f.hostelType != null) titleCase(f.hostelType),
      if (f.roomType != null) titleCase(f.roomType),
      ...f.amenities.map(titleCase),
    ];
    return parts.isEmpty ? 'No filters' : parts.join(', ');
  }

  // ---- favourites / compare ---------------------------------------------------------

  Future<void> _toggleFavourite(int id) async {
    try {
      final now = await FavouriteStore.instance.toggle(id);
      if (!mounted) return;
      setState(() {});
      showSnack(context, now ? 'Saved to favourites' : 'Removed from favourites');
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
    }
  }

  void _openHostel(Map<String, dynamic> h) {
    final id = asInt(h['id']);
    if (id == null) return;
    _api.logInteraction(id, 'view');
    Navigator.push(context, MaterialPageRoute(builder: (_) => HostelDetailScreen(id: id))).then((_) => setState(() {}));
  }

  Future<void> _createAlert() async {
    final ok = await runAction(
      context,
      () => _api.createAvailabilityAlert(
        university: _mode == SearchMode.university ? _university : null,
        city: _mode == SearchMode.city ? _city : null,
        hostelType: _filters.hostelType,
        maxPrice: _filters.maxPrice,
        latitude: _mode == SearchMode.nearby ? _lat : null,
        longitude: _mode == SearchMode.nearby ? _lng : null,
        radiusKm: 10,
      ),
      success: 'Alert created. We\'ll notify you when a matching hostel has a bed.',
    );
    if (ok) setState(() {});
  }

  Future<void> _requestUniversity() async {
    final name = await promptText(context, title: 'Request a university', hint: 'University name and campus', maxLines: 1, confirm: 'Send request');
    if (name == null || !mounted) return;
    await runAction(context, () => _api.requestUniversity(name), success: 'Thanks! The StayBuddy team will review your request.');
  }

  // ---- build --------------------------------------------------------------------------

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'Find a hostel',
      actions: [
        IconButton(
          tooltip: 'Favourites',
          icon: const Icon(Icons.favorite_border_rounded),
          onPressed: () => Navigator.push(context, MaterialPageRoute(builder: (_) => const FavouritesScreen())).then((_) => setState(() {})),
        ),
        PopupMenuButton<String>(
          onSelected: (v) {
            if (v == 'save') _savePreset();
            if (v == 'load') _loadPreset();
            if (v == 'alerts') Navigator.push(context, MaterialPageRoute(builder: (_) => const AvailabilityAlertsScreen()));
            if (v == 'request') _requestUniversity();
          },
          itemBuilder: (_) => const [
            PopupMenuItem(value: 'save', child: Text('Save filters as preset')),
            PopupMenuItem(value: 'load', child: Text('Load filter preset')),
            PopupMenuItem(value: 'alerts', child: Text('My availability alerts')),
            PopupMenuItem(value: 'request', child: Text('Request a university')),
          ],
        ),
      ],
      floatingActionButton: _compare.length >= 2
          ? FloatingActionButton.extended(
              backgroundColor: FX.button,
              foregroundColor: Colors.white,
              onPressed: () => Navigator.push(context, MaterialPageRoute(builder: (_) => CompareScreen(hostelIds: _compare.toList()))),
              icon: const Icon(Icons.compare_arrows_rounded),
              label: Text('Compare (${_compare.length})'),
            )
          : null,
      body: RefreshIndicator(
        color: FX.accent,
        onRefresh: _search,
        child: ListView(
          padding: const EdgeInsets.fromLTRB(16, 0, 16, 90),
          physics: const AlwaysScrollableScrollPhysics(),
          children: [
            _searchBar(),
            const SizedBox(height: 10),
            _modeChips(),
            if (_mode == SearchMode.nearby) _locationRow(),
            if (_mode == SearchMode.university) _campusRow(),
            if (_universities.isNotEmpty) _universityCards(),
            if (_recent.isNotEmpty) _recentSearches(),
            _filterRow(),
            if (_offline) _offlineBanner(),
            if (_radiusExpanded)
              _banner(Icons.zoom_out_map_rounded, _campusSearch ? 'No hostels within 10 km of the campus, so we expanded the search to 20 km.' : 'No hostels within 5 km, so we expanded the search to 10 km.', FX.warn),
            const SizedBox(height: 4),
            ..._resultsSection(),
          ],
        ),
      ),
    );
  }

  Widget _searchBar() {
    return TextField(
      controller: _searchCtrl,
      textInputAction: TextInputAction.search,
      onSubmitted: (v) {
        if (v.trim().isEmpty) return;
        // Typing a campus (e.g. "FAST Islamabad") searches around that campus.
        final campus = _campusFor(v.trim());
        setState(() {
          if (campus != null) {
            _mode = SearchMode.university;
            _university = campus.name;
            if (_filters.sort == 'recommended') _filters.sort = 'distance';
          } else {
            _mode = SearchMode.text;
          }
        });
        _search();
      },
      decoration: InputDecoration(
        hintText: 'Search by hostel name, area…',
        prefixIcon: const Icon(Icons.search_rounded),
        suffixIcon: IconButton(tooltip: 'Voice search', icon: const Icon(Icons.mic_rounded, color: FX.accent), onPressed: _voiceSearch),
      ),
    );
  }

  Widget _modeChips() {
    Widget chip(String label, SearchMode m, IconData icon) => Padding(
          padding: const EdgeInsets.only(right: 8),
          child: ChoiceChip(
            avatar: Icon(icon, size: 16),
            label: Text(label),
            selected: _mode == m,
            selectedColor: FX.accent.withValues(alpha: 0.18),
            onSelected: (_) async {
              if (m == SearchMode.university && (_university == null || _mode == SearchMode.university)) {
                final u = await _pickUniversity();
                if (u == null) return;
                _university = u;
                if (_campusFor(u) != null && _filters.sort == 'recommended') _filters.sort = 'distance';
              }
              if (m == SearchMode.city && _city == null) {
                if (!mounted) return;
                final c = await promptText(context, title: 'Search by city', hint: 'e.g. Lahore', maxLines: 1, confirm: 'Search');
                if (c == null) return;
                _city = c;
              }
              setState(() => _mode = m);
              _search();
            },
          ),
        );
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: Row(children: [
        chip('Near me', SearchMode.nearby, Icons.near_me_rounded),
        chip(_university ?? 'University', SearchMode.university, Icons.school_rounded),
        chip(_city ?? 'City', SearchMode.city, Icons.location_city_rounded),
      ]),
    );
  }

  Future<String?> _pickUniversity() {
    return showFeatureSheet<String>(
      context: context,
      backgroundColor: FX.sheet,
      builder: (ctx) => ListView(
        shrinkWrap: true,
        padding: const EdgeInsets.all(12),
        children: [
          Padding(padding: const EdgeInsets.all(8), child: Text('Choose a university', style: GoogleFonts.dmSans(fontSize: 17, fontWeight: FontWeight.w800))),
          ..._campuses.map((c) => ListTile(
                leading: const Icon(Icons.school_rounded, color: FX.accent),
                title: Text(c.name),
                subtitle: Text('${c.city} • hostels nearest the campus first'),
                onTap: () => Navigator.pop(ctx, c.name),
              )),
          // Other universities owners entered that we don't have a campus location for yet.
          ..._universities.where((u) => _campusFor('${u['university']}') == null).map((u) => ListTile(
                leading: const Icon(Icons.school_rounded, color: FX.accent),
                title: Text('${u['university']}'),
                subtitle: Text('${u['city'] ?? ''} • ${u['hostel_count']} hostels'),
                onTap: () => Navigator.pop(ctx, '${u['university']}'),
              )),
          ListTile(
            leading: const Icon(Icons.add_circle_outline),
            title: const Text('My university is not listed'),
            onTap: () {
              Navigator.pop(ctx);
              _requestUniversity();
            },
          ),
        ],
      ),
    );
  }

  Widget _locationRow() {
    return Padding(
      padding: const EdgeInsets.only(top: 8),
      child: Row(children: [
        Icon(_manualLocation ? Icons.edit_location_alt_rounded : Icons.gps_fixed_rounded, size: 18, color: FX.accent),
        const SizedBox(width: 6),
        Expanded(
          child: Text('$_locationLabel • within ${_radiusExpanded ? 10 : _radiusKm.round()} km',
              style: GoogleFonts.dmSans(fontSize: 12.5, color: FX.sub), overflow: TextOverflow.ellipsis),
        ),
        TextButton(onPressed: _correctLocation, child: const Text('Change place')),
      ]),
    );
  }

  Widget _campusRow() {
    final campus = _campusFor(_university);
    final radius = _radiusExpanded ? 20 : _placeRadiusKm.round();
    return Padding(
      padding: const EdgeInsets.only(top: 8),
      child: Row(children: [
        const Icon(Icons.school_rounded, size: 18, color: FX.accent),
        const SizedBox(width: 6),
        Expanded(
          child: Text(
            campus != null
                ? 'Within $radius km of ${campus.name}, nearest first'
                : 'Hostels listing ${_university ?? 'this university'}',
            style: GoogleFonts.dmSans(fontSize: 12.5, color: FX.sub),
            overflow: TextOverflow.ellipsis,
          ),
        ),
        TextButton(
          onPressed: () async {
            final u = await _pickUniversity();
            if (u == null) return;
            setState(() {
              _university = u;
              if (_campusFor(u) != null && _filters.sort == 'recommended') _filters.sort = 'distance';
            });
            _search();
          },
          child: const Text('Change'),
        ),
      ]),
    );
  }

  Widget _universityCards() {
    return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      const SectionTitle('Popular universities'),
      SizedBox(
        height: 86,
        child: ListView(
          scrollDirection: Axis.horizontal,
          children: [
            ..._universities.map((u) => GestureDetector(
                  onTap: () {
                    setState(() {
                      _university = '${u['university']}';
                      _mode = SearchMode.university;
                      if (_campusFor(_university) != null && _filters.sort == 'recommended') _filters.sort = 'distance';
                    });
                    _search();
                  },
                  child: Container(
                    width: 150,
                    margin: const EdgeInsets.only(right: 10),
                    padding: const EdgeInsets.all(12),
                    decoration: BoxDecoration(
                      color: _mode == SearchMode.university && _university == '${u['university']}' ? FX.accent : FX.card,
                      borderRadius: BorderRadius.circular(16),
                      border: Border.all(color: FX.border),
                    ),
                    child: Builder(builder: (context) {
                      final active = _mode == SearchMode.university && _university == '${u['university']}';
                      final c = active ? Colors.white : FX.text;
                      return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                        Icon(Icons.school_rounded, color: active ? Colors.white : FX.accent, size: 20),
                        const Spacer(),
                        Text('${u['university']}', maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, color: c)),
                        Text('${u['hostel_count']} hostels • ${u['city'] ?? ''}', maxLines: 1, style: GoogleFonts.dmSans(fontSize: 11.5, color: c.withValues(alpha: 0.75))),
                      ]);
                    }),
                  ),
                )),
            GestureDetector(
              onTap: _requestUniversity,
              child: Container(
                width: 130,
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(color: FX.surface, borderRadius: BorderRadius.circular(16), border: Border.all(color: FX.border)),
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  const Icon(Icons.add_rounded, color: FX.accent),
                  const Spacer(),
                  Text('Request university addition', style: GoogleFonts.dmSans(fontSize: 12, fontWeight: FontWeight.w700)),
                ]),
              ),
            ),
          ],
        ),
      ),
    ]);
  }

  Widget _recentSearches() {
    return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      const SectionTitle('Recent searches'),
      Wrap(
        spacing: 8,
        runSpacing: 6,
        children: _recent
            .map((r) => ActionChip(
                  avatar: Icon(r['source'] == 'voice' ? Icons.mic_none_rounded : Icons.history_rounded, size: 16),
                  label: Text('${r['query_text']}', overflow: TextOverflow.ellipsis),
                  onPressed: () {
                    final f = Map<String, dynamic>.from(r['filters'] as Map? ?? {});
                    setState(() {
                      if (f.containsKey('sort') || f.containsKey('amenities')) {
                        _filters = SearchFilters.fromJson(f);
                      }
                      final mode = f['mode']?.toString();
                      if (mode == 'university' && f['university'] != null) {
                        _mode = SearchMode.university;
                        _university = f['university'].toString();
                      } else if (mode == 'city' && f['city'] != null) {
                        _mode = SearchMode.city;
                        _city = f['city'].toString();
                      } else if (mode == 'nearby') {
                        _mode = SearchMode.nearby;
                      } else {
                        _mode = SearchMode.text;
                        _searchCtrl.text = '${r['query_text']}';
                      }
                    });
                    _search();
                  },
                ))
            .toList(),
      ),
    ]);
  }

  Widget _filterRow() {
    final chips = <Widget>[];
    void add(String label, VoidCallback onRemove) => chips.add(Padding(
          padding: const EdgeInsets.only(right: 6),
          child: InputChip(label: Text(label), onDeleted: () {
            onRemove();
            _search();
          }),
        ));
    if (_filters.minPrice != null || _filters.maxPrice != null) {
      add('PKR ${_filters.minPrice?.round() ?? 0}–${_filters.maxPrice?.round() ?? 'any'}', () => setState(() {
            _filters.minPrice = null;
            _filters.maxPrice = null;
          }));
    }
    if (_filters.hostelType != null) add(titleCase(_filters.hostelType), () => setState(() => _filters.hostelType = null));
    if (_filters.roomType != null) add('${titleCase(_filters.roomType)} room', () => setState(() => _filters.roomType = null));
    for (final a in _filters.amenities.toList()) {
      add(titleCase(a), () => setState(() => _filters.amenities.remove(a)));
    }
    return Padding(
      padding: const EdgeInsets.only(top: 10),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [
        FilledButton.tonalIcon(
          onPressed: _openFilters,
          icon: const Icon(Icons.tune_rounded, size: 18),
          label: Text(_filters.activeCount == 0 ? 'Filters' : 'Filters (${_filters.activeCount})'),
        ),
        const SizedBox(width: 8),
        Expanded(child: SingleChildScrollView(scrollDirection: Axis.horizontal, child: Row(children: chips))),
        PopupMenuButton<String>(
          tooltip: 'Sort',
          icon: const Icon(Icons.sort_rounded),
          initialValue: _filters.sort,
          onSelected: (v) {
            setState(() => _filters.sort = v);
            _search();
          },
          itemBuilder: (_) => const [
            PopupMenuItem(value: 'recommended', child: Text('Best match')),
            PopupMenuItem(value: 'distance', child: Text('Nearest')),
            PopupMenuItem(value: 'price', child: Text('Lowest price')),
            PopupMenuItem(value: 'rating', child: Text('Top rated')),
          ],
        ),
        ]),
        if (_hasAnythingToReset)
          Align(
            alignment: Alignment.centerLeft,
            child: TextButton.icon(
              onPressed: _resetAll,
              icon: const Icon(Icons.restart_alt_rounded, size: 18),
              label: const Text('Reset all filters'),
            ),
          ),
      ]),
    );
  }

  Widget _banner(IconData icon, String text, Color color, {Widget? action}) => Container(
        margin: const EdgeInsets.only(top: 10),
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(color: color.withValues(alpha: 0.12), borderRadius: BorderRadius.circular(14)),
        child: Row(children: [
          Icon(icon, color: color),
          const SizedBox(width: 10),
          Expanded(child: Text(text, style: GoogleFonts.dmSans(fontSize: 12.5, color: FX.text))),
          if (action != null) action,
        ]),
      );

  Widget _offlineBanner() => _banner(
        Icons.cloud_off_rounded,
        'You\'re offline. Showing saved results${_cachedAt != null ? ' from ${fmtDate(_cachedAt, time: true)}' : ''}.',
        Colors.blueGrey,
        action: TextButton(onPressed: _search, child: const Text('Retry')),
      );

  List<Widget> _resultsSection() {
    if (_loading) {
      return const [Padding(padding: EdgeInsets.all(40), child: Center(child: CircularProgressIndicator(color: FX.accent)))];
    }
    if (_error != null) {
      return [
        EmptyState(
          icon: Icons.cloud_off_rounded,
          title: 'Could not search hostels',
          message: _error,
          action: FilledButton.icon(style: FilledButton.styleFrom(backgroundColor: FX.button), onPressed: _search, icon: const Icon(Icons.refresh_rounded), label: const Text('Retry')),
        ),
      ];
    }
    final header = SectionTitle('${_results.length} hostel${_results.length == 1 ? '' : 's'} found');
    if (_results.length <= 1) {
      final suggestions = _suggestions();
      return [
        header,
        if (_results.isNotEmpty) ..._cards(),
        if (_results.isEmpty)
          FeatureCard(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text('No hostels match yet', style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 16)),
              const SizedBox(height: 4),
              Text('Get notified as soon as a matching hostel has a free bed.', style: GoogleFonts.dmSans(color: FX.sub)),
              const SizedBox(height: 10),
              FilledButton.icon(
                style: FilledButton.styleFrom(backgroundColor: FX.button),
                onPressed: _createAlert,
                icon: const Icon(Icons.notifications_active_outlined),
                label: const Text('Create availability alert'),
              ),
            ]),
          ),
        if (suggestions.isNotEmpty) ...[
          const SectionTitle('Try these to see more hostels'),
          Wrap(spacing: 8, runSpacing: 8, children: suggestions),
        ],
      ];
    }
    return [header, ..._cards()];
  }

  List<Widget> _suggestions() {
    final out = <Widget>[];
    ActionChip s(String label, VoidCallback apply) => ActionChip(
          avatar: const Icon(Icons.lightbulb_outline_rounded, size: 16),
          label: Text(label),
          onPressed: () {
            setState(apply);
            _search();
          },
        );
    if (_filters.maxPrice != null) out.add(s('Raise budget to PKR ${(_filters.maxPrice! * 1.25).round()}', () => _filters.maxPrice = (_filters.maxPrice! * 1.25).round()));
    for (final a in _filters.amenities.take(2)) {
      out.add(s('Remove "${titleCase(a)}"', () => _filters.amenities.remove(a)));
    }
    if (_filters.roomType != null) out.add(s('Any room type', () => _filters.roomType = null));
    if (_filters.hostelType != null) out.add(s('Any hostel type', () => _filters.hostelType = null));
    if (_mode == SearchMode.nearby && _radiusKm < 20) out.add(s('Search within 20 km', () => _radiusKm = 20));
    if (_mode != SearchMode.nearby) out.add(s('Search near me instead', () => _mode = SearchMode.nearby));
    return out;
  }

  List<Widget> _cards() => _results.map((h) {
        final id = asInt(h['id']) ?? 0;
        return HostelResultCard(
          hostel: h,
          score: _scores[id],
          isFavourite: FavouriteStore.instance.isFavourite(id),
          selectedForCompare: _compare.contains(id),
          onOpen: () => _openHostel(h),
          onToggleFavourite: () => _toggleFavourite(id),
          onCompareChanged: (v) {
            setState(() {
              if (!v) {
                _compare.remove(id);
              } else if (_compare.length >= 3) {
                showSnack(context, 'You can compare up to 3 hostels.');
              } else {
                _compare.add(id);
              }
            });
          },
        );
      }).toList();
}

class _FilterSheet extends StatefulWidget {
  final SearchFilters initial;
  final List<String> amenityOptions;
  final Future<int> Function(SearchFilters) countFor;
  const _FilterSheet({required this.initial, required this.amenityOptions, required this.countFor});

  @override
  State<_FilterSheet> createState() => _FilterSheetState();
}

class _FilterSheetState extends State<_FilterSheet> {
  late SearchFilters _f = widget.initial;
  late RangeValues _price = RangeValues((_f.minPrice ?? 0).toDouble(), (_f.maxPrice ?? 60000).toDouble().clamp(0, 60000));
  int? _count;
  bool _counting = false;
  Timer? _debounce;

  @override
  void initState() {
    super.initState();
    _recount();
  }

  @override
  void dispose() {
    _debounce?.cancel();
    super.dispose();
  }

  void _recount() {
    _debounce?.cancel();
    setState(() => _counting = true);
    _debounce = Timer(const Duration(milliseconds: 450), () async {
      try {
        final n = await widget.countFor(_f);
        if (mounted) setState(() => _count = n);
      } catch (_) {
        if (mounted) setState(() => _count = null);
      } finally {
        if (mounted) setState(() => _counting = false);
      }
    });
  }

  void _update(VoidCallback change) {
    setState(change);
    _recount();
  }

  Widget _choices(String title, List<(String?, String)> options, String? value, ValueChanged<String?> onChanged) {
    return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      SectionTitle(title),
      Wrap(
        spacing: 8,
        children: options
            .map((o) => ChoiceChip(
                  label: Text(o.$2),
                  selected: value == o.$1,
                  selectedColor: FX.accent.withValues(alpha: 0.18),
                  onSelected: (_) => onChanged(o.$1),
                ))
            .toList(),
      ),
    ]);
  }

  @override
  Widget build(BuildContext context) {
    return DraggableScrollableSheet(
      expand: false,
      initialChildSize: 0.85,
      maxChildSize: 0.95,
      builder: (context, controller) => Column(children: [
        Expanded(
          child: ListView(
            controller: controller,
            padding: const EdgeInsets.fromLTRB(20, 16, 20, 10),
            children: [
              Row(children: [
                Expanded(child: Text('Filters', style: GoogleFonts.dmSans(fontSize: 20, fontWeight: FontWeight.w800))),
                TextButton(
                  onPressed: () => _update(() {
                    _f = SearchFilters(sort: _f.sort);
                    _price = const RangeValues(0, 60000);
                  }),
                  child: const Text('Reset'),
                ),
              ]),
              SectionTitle('Monthly budget: PKR ${_price.start.round()} – ${_price.end >= 60000 ? 'any' : _price.end.round()}'),
              RangeSlider(
                values: _price,
                min: 0,
                max: 60000,
                divisions: 60,
                activeColor: FX.accent,
                onChanged: (v) => setState(() => _price = v),
                onChangeEnd: (v) => _update(() {
                  _f.minPrice = v.start <= 0 ? null : v.start.round();
                  _f.maxPrice = v.end >= 60000 ? null : v.end.round();
                }),
              ),
              _choices('Hostel type', const [(null, 'Any'), ('girls', 'Girls'), ('boys', 'Boys')], _f.hostelType, (v) => _update(() => _f.hostelType = v)),
              _choices('Room type', const [(null, 'Any'), ('single', 'Single'), ('double', 'Double'), ('dorm', 'Dorm')], _f.roomType, (v) => _update(() => _f.roomType = v)),
              const SectionTitle('Amenities'),
              Wrap(
                spacing: 8,
                runSpacing: 6,
                children: widget.amenityOptions
                    .map((a) => FilterChip(
                          label: Text(titleCase(a)),
                          selected: _f.amenities.contains(a),
                          selectedColor: FX.accent.withValues(alpha: 0.18),
                          onSelected: (v) => _update(() => v ? _f.amenities.add(a) : _f.amenities.remove(a)),
                        ))
                    .toList(),
              ),
              if (_count != null && _count! <= 1 && !_counting)
                Container(
                  margin: const EdgeInsets.only(top: 14),
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(color: FX.warn.withValues(alpha: 0.12), borderRadius: BorderRadius.circular(12)),
                  child: Text(
                    _count == 0
                        ? 'No hostels match. Try a higher budget, fewer amenities or any room type.'
                        : 'Only 1 hostel matches. Removing an amenity or widening the budget will show more.',
                    style: GoogleFonts.dmSans(fontSize: 12.5),
                  ),
                ),
            ],
          ),
        ),
        SafeArea(
          child: Padding(
            padding: const EdgeInsets.fromLTRB(20, 6, 20, 12),
            child: SizedBox(
              width: double.infinity,
              height: 50,
              child: FilledButton(
                style: FilledButton.styleFrom(backgroundColor: FX.button),
                onPressed: () => Navigator.pop(context, _f),
                child: _counting
                    ? const SizedBox(width: 20, height: 20, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white))
                    : Text(_count == null ? 'Show results' : 'Show $_count result${_count == 1 ? '' : 's'}'),
              ),
            ),
          ),
        ),
      ]),
    );
  }
}

/// UC2: manage availability alerts created when a search had no results.
class AvailabilityAlertsScreen extends StatelessWidget {
  const AvailabilityAlertsScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final key = GlobalKey<AsyncViewState<List<Map<String, dynamic>>>>();
    return FeatureScaffold(
      title: 'Availability alerts',
      body: AsyncView<List<Map<String, dynamic>>>(
        key: key,
        loader: () => Api().availabilityAlerts(),
        builder: (context, alerts, reload) {
          final active = alerts.where((a) => a['active'] != false).toList();
          if (active.isEmpty) {
            return ListView(children: const [EmptyState(icon: Icons.notifications_none_rounded, title: 'No alerts', message: 'When a search has no results you can create an alert here.')]);
          }
          return ListView(
            padding: const EdgeInsets.all(16),
            children: active
                .map((a) => FeatureCard(
                      child: Row(children: [
                        const Icon(Icons.notifications_active_rounded, color: FX.accent),
                        const SizedBox(width: 10),
                        Expanded(
                          child: Text(
                            [
                              if (a['university'] != null) 'Near ${a['university']}',
                              if (a['city'] != null) 'In ${a['city']}',
                              if (a['latitude'] != null) 'Within ${a['radius_km']} km of a location',
                              if (a['max_price'] != null) 'Up to PKR ${a['max_price']}',
                              if (a['hostel_type'] != null) titleCase(a['hostel_type']),
                              '${a['matched_hostels'] ?? 0} matches so far',
                            ].join(' • '),
                          ),
                        ),
                        IconButton(
                          icon: const Icon(Icons.delete_outline),
                          onPressed: () async {
                            final ok = await runAction(context, () => Api().deleteAvailabilityAlert(asInt(a['id'])!), success: 'Alert removed');
                            if (ok) reload();
                          },
                        ),
                      ]),
                    ))
                .toList(),
          );
        },
      ),
    );
  }
}
