import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../theme.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';

class StudentRoommateSearchScreen extends StatefulWidget {
  const StudentRoommateSearchScreen({
    super.key,
    required this.hostelId,
    required this.hostelName,
  });

  final int hostelId;
  final String hostelName;

  @override
  State<StudentRoommateSearchScreen> createState() =>
      _StudentRoommateSearchScreenState();
}

class _StudentRoommateSearchScreenState
    extends State<StudentRoommateSearchScreen> {
  final _university = TextEditingController();
  final _culture = TextEditingController();
  final _degree = TextEditingController();
  int? _semester;
  final _description = TextEditingController();
  final Map<String, String?> _lifestyle = {
    'sleep_schedule': null,
    'daily_schedule': null,
    'cleanliness': null,
    'food_preference': null,
    'study_habits': null,
    'smoking_preference': null,
    'guest_policy': null,
    'noise_preference': null,
  };
  final _requestReason = TextEditingController();
  List<Map<String, dynamic>> _matches = const [];
  bool _shareProfile = false;
  bool _loading = true;
  bool _saving = false;
  bool _searching = false;
  bool _hasSearched = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _loadPreferences();
  }

  @override
  void dispose() {
    _university.dispose();
    _culture.dispose();
    _degree.dispose();
    _description.dispose();
    _requestReason.dispose();
    super.dispose();
  }

  Future<void> _loadPreferences() async {
    try {
      final result = await Api().getRoomPreferences(widget.hostelId);
      final preference = Map<String, dynamic>.from(
        result['preference'] as Map? ?? const {},
      );
      if (mounted) {
        setState(() {
          _university.text = preference['university_preference']?.toString() ?? '';
          _culture.text = preference['culture_preference']?.toString() ?? '';
          _degree.text = preference['degree_program']?.toString() ?? '';
          _semester = int.tryParse('${preference['semester'] ?? ''}');
          _description.text = preference['roommate_description']?.toString() ?? '';
          for (final key in _lifestyle.keys) {
            final value = preference[key]?.toString();
            _lifestyle[key] = _options[key]!.contains(value) ? value : null;
          }
          _shareProfile = preference['share_profile'] == true;
        });
      }
    } catch (error) {
      if (mounted) setState(() => _error = error.toString().replaceFirst('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<bool> _save({required bool showMessage}) async {
    final degree = _degree.text.trim();
    if (degree.length < 2 || !RegExp(r'[A-Za-z]').hasMatch(degree) || _semester == null) {
      setState(() => _error = degree.length < 2 || !RegExp(r'[A-Za-z]').hasMatch(degree)
          ? 'Enter your degree programme (e.g. BS Computer Science).'
          : 'Choose your current semester.');
      return false;
    }
    setState(() {
      _saving = true;
      _error = null;
    });
    try {
      await Api().saveRoomPreferences(
        hostelId: widget.hostelId,
        culture: _culture.text,
        university: _university.text,
        shareProfile: _shareProfile,
        sleepSchedule: _lifestyle['sleep_schedule'],
        dailySchedule: _lifestyle['daily_schedule'],
        cleanliness: _lifestyle['cleanliness'],
        foodPreference: _lifestyle['food_preference'],
        studyHabits: _lifestyle['study_habits'],
        smokingPreference: _lifestyle['smoking_preference'],
        guestPolicy: _lifestyle['guest_policy'],
        noisePreference: _lifestyle['noise_preference'],
        description: _description.text,
        degreeProgram: degree,
        semester: _semester,
      );
      if (showMessage && mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Roommate preferences saved.')),
        );
      }
      return true;
    } catch (error) {
      if (mounted) setState(() => _error = error.toString().replaceFirst('Exception: ', ''));
      return false;
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  Future<void> _findMatches() async {
    if (!_shareProfile) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Turn on profile sharing to find matches.')),
      );
      return;
    }
    setState(() {
      _searching = true;
      _error = null;
      _matches = const [];
    });
    try {
      if (!await _save(showMessage: false)) return;
      final result = await Api().getStudentRoommateMatches(widget.hostelId);
      final matches = List<dynamic>.from(result['matches'] as List? ?? const [])
          .whereType<Map>()
          .map((match) => Map<String, dynamic>.from(match))
          .toList();
      if (mounted) {
        setState(() {
          _matches = matches;
          _hasSearched = true;
        });
      }
    } catch (error) {
      if (mounted) setState(() => _error = error.toString().replaceFirst('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _searching = false);
    }
  }

  @override
  Widget build(BuildContext context) => ResponsiveShell(
        child: Scaffold(
          backgroundColor: Colors.transparent,
          body: VideoBackground(
            assetPath: 'assets/images/background.mp4',
            overlayOpacity: .48,
            tintColor: AppTheme.tealDeep,
            tintOpacity: .34,
            cardMargin: const EdgeInsets.all(14),
            cardRadius: 32,
            child: SafeArea(
              child: Column(
                children: [
                  Padding(
                    padding: const EdgeInsets.fromLTRB(12, 8, 16, 8),
                    child: Row(
                      children: [
                        IconButton(
                          onPressed: () => Navigator.pop(context),
                          icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                        ),
                        const SizedBox(width: 7),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text('Select Roommate Match', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w800)),
                              Text(widget.hostelName, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 11)),
                            ],
                          ),
                        ),
                        IconButton(
                          tooltip: 'Reload preferences',
                          onPressed: _loading ? null : _loadPreferences,
                          icon: const Icon(Icons.refresh_rounded, color: AppTheme.tealMint),
                        ),
                      ],
                    ),
                  ),
                  Expanded(
                    child: Center(
                      child: SizedBox(
                        width: ResponsiveShell.isWebPreview(context)
                            ? 900
                            : double.infinity,
                        child: _loading
                            ? const Center(
                                child: CircularProgressIndicator(
                                  color: AppTheme.tealMint,
                                ),
                              )
                            : ListView(
                                padding:
                                    const EdgeInsets.fromLTRB(20, 14, 20, 28),
                                children: [
                              _introCard(),
                              const SizedBox(height: 17),
                              _preferencesCard(),
                              const SizedBox(height: 14),
                              _sharingCard(),
                              if (_error != null) ...[
                                const SizedBox(height: 10),
                                _notice(_error!, Icons.error_outline_rounded, const Color(0xFFFFA29B)),
                              ],
                              const SizedBox(height: 12),
                              OutlinedButton.icon(
                                onPressed: _saving || _searching
                                    ? null
                                    : () async {
                                        await _save(showMessage: true);
                                      },
                                icon: _saving ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2)) : const Icon(Icons.save_outlined),
                                label: const Text('Save preferences'),
                                style: OutlinedButton.styleFrom(foregroundColor: AppTheme.tealMint, disabledForegroundColor: const Color(0xFFB7D8D4), side: BorderSide(color: AppTheme.tealMint.withOpacity(.45)), minimumSize: const Size.fromHeight(46)),
                              ),
                              const SizedBox(height: 9),
                              FilledButton.icon(
                                onPressed: !_shareProfile || _saving || _searching ? null : _findMatches,
                                icon: _searching ? const SizedBox(width: 17, height: 17, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white)) : const Icon(Icons.psychology_alt_rounded),
                                label: Text(_searching ? 'Searching…' : 'Find roommate matches'),
                                style: FilledButton.styleFrom(backgroundColor: AppTheme.teal, foregroundColor: Colors.white, disabledBackgroundColor: Colors.white.withOpacity(.12), disabledForegroundColor: Colors.white70, minimumSize: const Size.fromHeight(48)),
                              ),
                              if (_matches.isNotEmpty) ...[
                                const SizedBox(height: 22),
                                Row(
                                  children: [
                                    Expanded(child: Text('Roommate suggestions', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w800))),
                                    _badge('COMPATIBILITY MATCH', AppTheme.tealMint),
                                  ],
                                ),
                                const SizedBox(height: 6),
                                Text('Suggestions are ranked by lifestyle and study signals both residents chose to share.', style: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 11)),
                                const SizedBox(height: 3),
                                Text('The percentage compares the details available from both profiles.', style: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 10)),
                                const SizedBox(height: 10),
                                ..._matches.map(_matchCard),
                                _notice('These are suggestions only. Your warden still approves room assignments.', Icons.info_outline_rounded, AppTheme.tealMint),
                              ] else if (_hasSearched && !_searching && _shareProfile && _error == null) ...[
                                const SizedBox(height: 16),
                                _notice('No opted-in roommate suggestions are available yet. Try again later.', Icons.people_outline_rounded, AppTheme.tealMint),
                              ],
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

  Widget _introCard() => Container(
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          gradient: const LinearGradient(colors: [Color(0xFF075A52), Color(0xFF073D3B)]),
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: AppTheme.tealMint.withOpacity(.3)),
        ),
        child: Row(
          children: [
            Container(width: 46, height: 46, decoration: BoxDecoration(color: AppTheme.tealMint.withOpacity(.14), borderRadius: BorderRadius.circular(15)), child: const Icon(Icons.psychology_alt_rounded, color: AppTheme.tealMint)),
            const SizedBox(width: 12),
            Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text('Find a compatible roommate', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 14)),
              const SizedBox(height: 4),
              Text('Choose the lifestyle and study preferences that matter to you. Matching is based on opted-in residents.', style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), height: 1.35, fontSize: 11)),
            ])),
          ],
        ),
      );

  Widget _preferencesCard() => Container(
        padding: const EdgeInsets.all(15),
        decoration: BoxDecoration(color: const Color(0xD000292A), borderRadius: BorderRadius.circular(20), border: Border.all(color: Colors.white.withOpacity(.1))),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Your matching profile', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 14)),
            const SizedBox(height: 12),
            _input(_university, 'Preferred university', Icons.school_outlined, maxLength: 240),
            const SizedBox(height: 11),
            _input(_culture, 'Preferred culture', Icons.public_rounded),
            const SizedBox(height: 11),
            _input(_degree, 'Degree programme (required)', Icons.workspace_premium_outlined, maxLength: 120),
            const SizedBox(height: 11),
            DropdownButtonFormField<int>(
              value: _semester,
              dropdownColor: const Color(0xFF063B39),
              iconEnabledColor: AppTheme.tealMint,
              style: GoogleFonts.dmSans(color: Colors.white, fontSize: 12),
              hint: Text('Choose semester', style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 12)),
              decoration: InputDecoration(
                labelText: 'Semester (required)',
                prefixIcon: const Icon(Icons.timeline_rounded, size: 18, color: AppTheme.tealMint),
                filled: true,
                fillColor: const Color(0xAA002423),
                labelStyle: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 11),
                contentPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
                border: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: BorderSide(color: Colors.white.withOpacity(.12))),
                enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: BorderSide(color: Colors.white.withOpacity(.12))),
              ),
              items: [for (var i = 1; i <= 12; i++) DropdownMenuItem(value: i, child: Text('Semester $i'))],
              onChanged: (value) => setState(() => _semester = value),
            ),
            const SizedBox(height: 11),
            _choice('Sleep schedule', 'sleep_schedule', ['Early bird', 'Night owl', 'Flexible'], Icons.nightlight_round),
            const SizedBox(height: 10),
            _choice('Daily schedule', 'daily_schedule', ['Morning', 'Daytime', 'Evening', 'Night', 'Flexible'], Icons.schedule_rounded),
            const SizedBox(height: 10),
            _choice('Cleanliness', 'cleanliness', ['Relaxed', 'Moderate', 'Very tidy'], Icons.cleaning_services_outlined),
            const SizedBox(height: 10),
            _choice('Food preference', 'food_preference', ['Vegetarian', 'Non-vegetarian', 'Both'], Icons.restaurant_outlined),
            const SizedBox(height: 10),
            _choice('Study habits', 'study_habits', ['Quiet study', 'Group study', 'Flexible'], Icons.menu_book_outlined),
            const SizedBox(height: 10),
            _choice('Smoking preference', 'smoking_preference', ['Non-smoker', 'Smoker', 'No preference'], Icons.smoke_free_rounded),
            const SizedBox(height: 10),
            _choice('Guest policy', 'guest_policy', ['No guests', 'Occasional guests', 'Comfortable with guests'], Icons.group_outlined),
            const SizedBox(height: 10),
            _choice('Noise preference', 'noise_preference', ['Quiet', 'Moderate', 'Noise-tolerant'], Icons.volume_down_outlined),
            const SizedBox(height: 12),
            TextField(
              controller: _description,
              maxLength: 1000,
              minLines: 3,
              maxLines: 5,
              style: GoogleFonts.dmSans(color: Colors.white, fontSize: 12),
              decoration: InputDecoration(
                labelText: 'Anything else your roommate should know?',
                hintText: 'Share routines, boundaries, interests, or other preferences not listed above…',
                alignLabelWithHint: true,
                prefixIcon: const Padding(padding: EdgeInsets.only(bottom: 48), child: Icon(Icons.edit_note_rounded, color: AppTheme.tealMint)),
                helperText: 'Optional · Only used to find shared compatibility keywords.',
                labelStyle: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 11),
                floatingLabelStyle: GoogleFonts.dmSans(color: AppTheme.tealMint, fontSize: 12),
                hintStyle: GoogleFonts.dmSans(color: Colors.white54, fontSize: 11),
                enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: BorderSide(color: Colors.white.withOpacity(.12))),
                focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: const BorderSide(color: AppTheme.tealMint)),
                helperStyle: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 10),
                counterStyle: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 9),
                filled: true,
                fillColor: const Color(0xAA002423),
                border: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: BorderSide(color: Colors.white.withOpacity(.12))),
              ),
            ),
            const SizedBox(height: 5),
            Text('Degree programme and semester are required; everything else is optional. Tell us openly about routines or preferences we did not ask about; matching looks for shared keywords in this description. Your full description is not shown to other residents.', style: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 11, height: 1.3)),
          ],
        ),
      );

  static const Map<String, List<String>> _options = {
    'sleep_schedule': ['Early bird', 'Night owl', 'Flexible'],
    'daily_schedule': ['Morning', 'Daytime', 'Evening', 'Night', 'Flexible'],
    'cleanliness': ['Relaxed', 'Moderate', 'Very tidy'],
    'food_preference': ['Vegetarian', 'Non-vegetarian', 'Both'],
    'study_habits': ['Quiet study', 'Group study', 'Flexible'],
    'smoking_preference': ['Non-smoker', 'Smoker', 'No preference'],
    'guest_policy': ['No guests', 'Occasional guests', 'Comfortable with guests'],
    'noise_preference': ['Quiet', 'Moderate', 'Noise-tolerant'],
  };

  Widget _choice(String label, String key, List<String> values, IconData icon) => DropdownButtonFormField<String>(
        value: _lifestyle[key] ?? '',
        dropdownColor: const Color(0xFF063B39),
        iconEnabledColor: AppTheme.tealMint,
        style: GoogleFonts.dmSans(color: Colors.white, fontSize: 12),
        decoration: InputDecoration(
          labelText: label,
          prefixIcon: Icon(icon, size: 18, color: AppTheme.tealMint),
          filled: true,
          fillColor: const Color(0xAA002423),
          labelStyle: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 11),
          contentPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
          border: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: BorderSide(color: Colors.white.withOpacity(.12))),
          enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: BorderSide(color: Colors.white.withOpacity(.12))),
        ),
        items: [
          DropdownMenuItem<String>(value: '', child: Text('No preference', style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4)))),
          ...values.map((value) => DropdownMenuItem(value: value, child: Text(value))),
        ],
        onChanged: (value) => setState(() => _lifestyle[key] = value == '' ? null : value),
      );

  Widget _input(TextEditingController controller, String label, IconData icon, {int maxLength = 160}) => TextField(
        controller: controller,
        maxLength: maxLength,
        style: GoogleFonts.dmSans(color: Colors.white, fontSize: 12),
        decoration: InputDecoration(
          counterText: '',
          labelText: label,
          prefixIcon: Icon(icon, size: 19, color: AppTheme.tealMint),
          filled: true,
          fillColor: const Color(0xAA002423),
          labelStyle: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 11),
          contentPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 13),
          border: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: BorderSide(color: Colors.white.withOpacity(.12))),
          enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: BorderSide(color: Colors.white.withOpacity(.12))),
          focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: const BorderSide(color: AppTheme.tealMint)),
        ),
      );

  Widget _sharingCard() => Container(
        decoration: BoxDecoration(color: AppTheme.tealMint.withOpacity(.07), borderRadius: BorderRadius.circular(17), border: Border.all(color: AppTheme.tealMint.withOpacity(.2))),
        child: SwitchListTile.adaptive(
          value: _shareProfile,
          activeColor: AppTheme.tealMint,
          onChanged: (value) => setState(() => _shareProfile = value),
          title: Text('Share my profile for matching', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 12, fontWeight: FontWeight.w800)),
          subtitle: Text('Other opted-in residents can see your name and university in suggestions. Your selected preferences are used to find compatible matches. Turn this off whenever you like.', style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), height: 1.3, fontSize: 11)),
        ),
      );

  Widget _matchCard(Map<String, dynamic> match) {
    final availableBeds = int.tryParse(match['available_beds']?.toString() ?? '') ?? 0;
    final hasFreeBed = availableBeds > 0;
    final affiliation = [match['university'], match['department']]
        .where((value) => value != null && value.toString().trim().isNotEmpty)
        .join(' · ');
    return Container(
      margin: const EdgeInsets.only(bottom: 9),
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(color: const Color(0xD000292A), borderRadius: BorderRadius.circular(17), border: Border.all(color: AppTheme.tealMint.withOpacity(.17))),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(children: [
            CircleAvatar(backgroundColor: AppTheme.tealMint.withOpacity(.12), child: const Icon(Icons.person_rounded, color: AppTheme.tealMint)),
            const SizedBox(width: 11),
            Expanded(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text(match['name']?.toString() ?? 'Resident', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800, fontSize: 13)),
              Text(affiliation.isEmpty ? 'Hostel resident' : affiliation, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 11)),
            ])),
            const SizedBox(width: 8),
            _badge('${match['compatibility_score'] ?? 0}% MATCH', AppTheme.tealMint),
          ]),
          if ((match['compatibility_reasons'] as List? ?? const []).isNotEmpty) ...[
            const SizedBox(height: 8),
            Text((match['compatibility_reasons'] as List).join(' · '), style: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 10, height: 1.35)),
          ],
          const SizedBox(height: 10),
          OutlinedButton.icon(
            onPressed: match['room_id'] == null || !hasFreeBed || _saving ? null : () => _selectMatch(match),
            icon: const Icon(Icons.bed_outlined, size: 17),
            label: Text(match['room_id'] == null ? 'No assigned room available' : !hasFreeBed ? 'No free bed in this room' : 'Select match & choose a bed'),
            // Round 22: readable label when the button is disabled (no free bed / no room).
            style: OutlinedButton.styleFrom(
              foregroundColor: AppTheme.tealMint,
              disabledForegroundColor: const Color(0xFFB7D8D4),
              side: BorderSide(color: AppTheme.tealMint.withOpacity(.35)),
            ),
          ),
        ],
      ),
    );
  }

  Future<void> _selectMatch(Map<String, dynamic> match) async {
    final roomId = int.tryParse(match['room_id']?.toString() ?? '');
    final candidateId = int.tryParse(match['user_id']?.toString() ?? '');
    if (roomId == null || candidateId == null) return;
    setState(() => _saving = true);
    try {
      final response = await Api().getBedAvailability(widget.hostelId);
      final rooms = List<Map<String, dynamic>>.from(
        (response['rooms'] as List? ?? const []).whereType<Map>().map((room) => Map<String, dynamic>.from(room)),
      );
      Map<String, dynamic>? room;
      for (final item in rooms) {
        if (int.tryParse(item['id']?.toString() ?? '') == roomId) {
          room = item;
          break;
        }
      }
      final selectedRoom = room;
      final beds = List<Map<String, dynamic>>.from(
        (room?['beds'] as List? ?? const []).whereType<Map>().map((bed) => Map<String, dynamic>.from(bed)),
      ).where((bed) => bed['status']?.toString() == 'available').toList();
      if (selectedRoom == null || beds.isEmpty) {
        if (mounted) ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('This roommate’s room has no available beds right now.')));
        return;
      }
      _requestReason.clear();
      String? selectedBed;
      final accepted = await showDialog<bool>(
        context: context,
        builder: (dialogContext) => StatefulBuilder(builder: (context, setDialogState) => AlertDialog(
          backgroundColor: const Color(0xFF063B39),
          title: Text('Choose bed', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800)),
          content: SizedBox(width: 420, child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
            // Round 19c: floor labels already say "Floor 2", so no extra "Floor".
            Text('${'${selectedRoom['floor_label'] ?? ''}'.toLowerCase().contains('floor') ? selectedRoom['floor_label'] : 'Floor ${selectedRoom['floor_label'] ?? ''}'} · Room ${selectedRoom['room_number'] ?? ''}', style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4))),
            const SizedBox(height: 12),
            Wrap(spacing: 8, runSpacing: 8, children: beds.map((bed) {
              final number = bed['bed_number'].toString();
              return ChoiceChip(label: Text('Bed $number'), selected: selectedBed == number, onSelected: (_) => setDialogState(() => selectedBed = number));
            }).toList()),
            const SizedBox(height: 12),
            // Round 19c: dark field so the typed reason is readable (the theme fills inputs white).
            TextField(controller: _requestReason, maxLines: 2, onChanged: (_) => setDialogState(() {}), cursorColor: Colors.white,
              style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13),
              decoration: InputDecoration(
                labelText: 'Reason for request', hintText: 'e.g. We study together',
                labelStyle: const TextStyle(color: Color(0xFFB7D8D4)), floatingLabelStyle: const TextStyle(color: Color(0xFF5DCAA5)),
                hintStyle: const TextStyle(color: Colors.white38),
                filled: true, fillColor: Colors.black.withOpacity(.22),
                enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(12), borderSide: BorderSide(color: Colors.white.withOpacity(.25))),
                focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(12), borderSide: const BorderSide(color: Color(0xFF5DCAA5))),
              )),
            const SizedBox(height: 8),
            Text('The request goes to your warden for approval.', style: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 11)),
          ])),
          // Round 19c: Cancel at the bottom-left, Send request at the bottom-right, both inside the box.
          actionsPadding: const EdgeInsets.fromLTRB(20, 0, 20, 18),
          actions: [
            Row(children: [
              Flexible(child: TextButton(style: TextButton.styleFrom(foregroundColor: Colors.white), onPressed: () => Navigator.pop(dialogContext, false), child: const Text('Cancel', overflow: TextOverflow.ellipsis))),
              const Spacer(),
              Flexible(flex: 3, child: FilledButton(style: FilledButton.styleFrom(backgroundColor: const Color(0xFF0E7C74), foregroundColor: Colors.white, disabledBackgroundColor: Colors.white.withOpacity(.12), disabledForegroundColor: Colors.white60), onPressed: selectedBed == null || _requestReason.text.trim().length < 3 ? null : () => Navigator.pop(dialogContext, true), child: const Text('Send request', overflow: TextOverflow.ellipsis))),
            ]),
          ],
        )),
      );
      if (accepted != true || selectedBed == null) return;
      await Api().createRoomChangeRequest(hostelId: widget.hostelId, reason: _requestReason.text, requestedRoomId: roomId, requestedBedNumber: selectedBed!, requestedRoommateUserId: candidateId);
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Bed request sent to your warden.')));
    } catch (error) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  Widget _badge(String label, Color color) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
        decoration: BoxDecoration(color: color.withOpacity(.12), borderRadius: BorderRadius.circular(20)),
        child: Text(label, style: GoogleFonts.dmSans(color: color, fontSize: 8, fontWeight: FontWeight.w800)),
      );

  Widget _notice(String text, IconData icon, Color color) => Container(
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(color: color.withOpacity(.08), borderRadius: BorderRadius.circular(14), border: Border.all(color: color.withOpacity(.18))),
        child: Row(children: [Icon(icon, color: color, size: 18), const SizedBox(width: 9), Expanded(child: Text(text, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), height: 1.35, fontSize: 11)))]),
      );
}
