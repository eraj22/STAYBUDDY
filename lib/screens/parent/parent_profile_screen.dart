import 'package:flutter/material.dart';
import '../../widgets/change_password_dialog.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:video_player/video_player.dart';
import '../../widgets/static_background.dart';
import '../../api.dart';
import '../../utils/session.dart';
import '../../widgets/cnic_upload.dart';

class ParentProfileScreen extends StatefulWidget {
  const ParentProfileScreen({super.key});

  @override
  State<ParentProfileScreen> createState() =>
      _ParentProfileScreenState();
}

class _ParentProfileScreenState
    extends State<ParentProfileScreen> {
  late VideoPlayerController _videoController;
  String parentName = 'Parent';
  String parentEmail = '';
  String parentPhone = '';
  String parentRelation = '';
  String parentCnic = '';
  Map<String, dynamic> _child = const {};
  List<Map<String, dynamic>> _children = const [];

  static const Color background = Color(0xFF063E40);
  static const Color darkTeal = Color(0xFF074F51);
  static const Color teal = Color(0xFF0A6B6E);
  static const Color mint = Color(0xFF5DCAA5);
  static const Color green = Color(0xFF35EE96);
  static const Color red = Color(0xFFFF6B6B);


  @override
  void initState() {
    super.initState();
    _loadProfile();

    _videoController = VideoPlayerController.asset(
      'assets/images/background.mp4',
    ); // background video replaced by a static image
  }

  Future<void> _loadProfile() async {
    try {
      final user = await Api().getParentProfile();
      try {
        final linked = await Api().getJson('/api/parent/linked-children');
        _children = Api().listOf(linked, 'children');
      } catch (_) {}
      final children = await Api().getParentChildren();
      Map<String, dynamic> linkedChild = const {};
      if (children.isNotEmpty && children.first is Map) {
        final child = Map<String, dynamic>.from(children.first as Map);
        final id = int.tryParse(child['id']?.toString() ?? '');
        if (id != null) {
          final overview = await Api().getParentChildOverview(id);
          final profile = overview['student'];
          final bookings = overview['bookings'] as List? ?? const [];
          final bookingRows = bookings.whereType<Map>().toList();
          final booking = bookingRows.firstWhere((row) => row['status']?.toString() == 'confirmed', orElse: () => bookingRows.isEmpty ? const {} : bookingRows.first);
          linkedChild = {...child, if (profile is Map) ...Map<String, dynamic>.from(profile), ...Map<String, dynamic>.from(booking)};
        }
      }
      if (!mounted) return;
      setState(() {
        parentName = user['name']?.toString().trim().isNotEmpty == true ? user['name'].toString() : 'Parent';
        parentEmail = user['personal_email']?.toString().trim() ?? '';
        parentPhone = user['phone']?.toString().trim() ?? '';
        parentRelation = user['relation']?.toString().trim() ?? '';
        parentCnic = user['cnic']?.toString().replaceAll(RegExp(r'\D'), '') ?? '';
        _child = linkedChild;
      });
    } catch (_) {}
  }

  @override
  void dispose() {
    _videoController.dispose();
    super.dispose();
  }

  void _showComingSoon(String title) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('$title will be connected later.'),
        behavior: SnackBarBehavior.floating,
        backgroundColor: darkTeal,
      ),
    );
  }

  void _showLogoutDialog() {
    showDialog(
      context: context,
      useRootNavigator: false,
      builder: (dialogContext) {
        return AlertDialog(
          backgroundColor: const Color(0xFF003434),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(22),
          ),
          title: Text(
            'Logout',
            style: GoogleFonts.dmSans(
              color: Colors.white,
              fontWeight: FontWeight.w800,
            ),
          ),
          content: Text(
            'Are you sure you want to logout from your Parent account?',
            style: GoogleFonts.dmSans(
              color: Colors.white60,
              fontSize: 12,
              height: 1.45,
            ),
          ),
          actions: [
            TextButton(
              onPressed: () {
                Navigator.pop(dialogContext);
              },
              child: Text(
                'Cancel',
                style: GoogleFonts.dmSans(
                  color: Colors.white54,
                ),
              ),
            ),
            TextButton(
              onPressed: () {
                Navigator.pop(dialogContext);
                signOut();
              },
              child: Text(
                'Logout',
                style: GoogleFonts.dmSans(
                  color: red,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
          ],
        );
      },
    );
  }

  void _showEditProfileDialog() {
    final nameController = TextEditingController(text: parentName);
    final emailController = TextEditingController(text: parentEmail);
    final phoneController = TextEditingController(text: parentPhone.replaceAll(RegExp(r'\D'), ''));
    final cnicController = TextEditingController(text: parentCnic);
    // Round 18: the saved relation always shows (even one outside the usual
    // list), and every field's text is black on the white inputs.
    final current = parentRelation.trim().toLowerCase();
    final relations = <String>['father', 'mother', 'brother', 'sister', 'sibling', 'uncle', 'aunt', 'grandparent', 'guardian'];
    if (current.isNotEmpty && !relations.contains(current)) relations.add(current);
    String selectedRelation = current;
    const fieldText = TextStyle(color: Colors.black87, fontSize: 14);

    showDialog(
      context: context,
      useRootNavigator: false,
      builder: (dialogContext) => AlertDialog(
        backgroundColor: const Color(0xFF063E40),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(22),
        ),
        title: Text(
          'Edit Profile',
          style: GoogleFonts.dmSans(
            color: Colors.white,
            fontWeight: FontWeight.w800,
          ),
        ),
        content: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
            Text(
              'Full Name',
              style: GoogleFonts.dmSans(
                color: Colors.white70,
                fontSize: 11,
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: 7),
            TextField(
              style: fieldText,
              controller: nameController,
              decoration: const InputDecoration(
                hintText: 'Enter your full name',
                prefixIcon: Icon(Icons.person_outline_rounded),
              ),
            ),
            const SizedBox(height: 16),
            Text(
              'Personal Email (optional)',
              style: GoogleFonts.dmSans(
                color: Colors.white70,
                fontSize: 11,
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: 7),
            TextField(
              style: fieldText,
              controller: emailController,
              keyboardType: TextInputType.emailAddress,
              decoration: const InputDecoration(
                hintText: 'Enter your personal email',
                prefixIcon: Icon(Icons.email_outlined),
              ),
            ),
            const SizedBox(height: 16),
            Text(
              'Phone Number',
              style: GoogleFonts.dmSans(
                color: Colors.white70,
                fontSize: 11,
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: 7),
            TextField(
              style: fieldText,
              controller: phoneController,
              keyboardType: TextInputType.phone,
              inputFormatters: [FilteringTextInputFormatter.digitsOnly, LengthLimitingTextInputFormatter(11)],
              decoration: const InputDecoration(
                hintText: '03XXXXXXXXX',
                prefixIcon: Icon(Icons.phone_outlined),
              ),
            ),
            const SizedBox(height: 16),
            Text(
              'Relation with Child',
              style: GoogleFonts.dmSans(
                color: Colors.white70,
                fontSize: 11,
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: 7),
            StatefulBuilder(
              builder: (context, setDialogState) => DropdownButtonFormField<String>(
                initialValue: selectedRelation.isEmpty ? null : selectedRelation,
                dropdownColor: const Color(0xFF063E40),
                style: GoogleFonts.dmSans(color: Colors.black87),
                selectedItemBuilder: (_) => relations
                    .map((relation) => Align(
                          alignment: Alignment.centerLeft,
                          child: Text(
                            '${relation[0].toUpperCase()}${relation.substring(1)}',
                            style: GoogleFonts.dmSans(color: Colors.black87, fontSize: 14),
                          ),
                        ))
                    .toList(),
                decoration: const InputDecoration(
                  hintText: 'Select relation',
                  prefixIcon: Icon(Icons.family_restroom_rounded),
                ),
                items: relations
                    .map((relation) => DropdownMenuItem(
                          value: relation,
                          child: Text(
                            '${relation[0].toUpperCase()}${relation.substring(1)}',
                            style: GoogleFonts.dmSans(color: Colors.white),
                          ),
                        ))
                    .toList(),
                onChanged: (value) => setDialogState(
                  () => selectedRelation = value ?? '',
                ),
              ),
            ),
            const SizedBox(height: 16),
            Text(
              'CNIC',
              style: GoogleFonts.dmSans(
                color: Colors.white70,
                fontSize: 11,
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: 7),
            TextField(
              style: fieldText,
              controller: cnicController,
              keyboardType: TextInputType.number,
              inputFormatters: [FilteringTextInputFormatter.digitsOnly, LengthLimitingTextInputFormatter(13)],
              decoration: const InputDecoration(
                hintText: '13-digit CNIC number',
                prefixIcon: Icon(Icons.badge_outlined),
              ),
            ),
          ],
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(dialogContext),
            style: TextButton.styleFrom(
              foregroundColor: mint,
            ),
            child: const Text('Cancel'),
          ),
          ElevatedButton(
            onPressed: () async {
              final name = nameController.text.trim();
              final email = emailController.text.trim();
              final phone = phoneController.text.trim();
              final cnic = cnicController.text.trim();
              final emailOk = email.isEmpty || RegExp(r'^[^\s@]+@[^\s@]+\.[^\s@]+$').hasMatch(email);
              if (name.length < 2 ||
                  !RegExp(r'^03\d{9}$').hasMatch(phone) ||
                  selectedRelation.isEmpty ||
                  !RegExp(r'^\d{13}$').hasMatch(cnic) ||
                  !emailOk) {
                ScaffoldMessenger.of(context).showSnackBar(
                  const SnackBar(
                    content: Text('Enter a name, valid 03XXXXXXXXX phone, relation and 13-digit CNIC. Personal email is optional.'),
                    behavior: SnackBarBehavior.floating,
                  ),
                );
                return;
              }
              try {
                final profile = await Api().updateParentProfile(
                  name: name,
                  personalEmail: email,
                  phone: phone,
                  relation: selectedRelation,
                  cnic: cnic,
                );
                if (!mounted) return;
                setState(() {
                  parentName = profile['name']?.toString() ?? parentName;
                  parentEmail = profile['personal_email']?.toString() ?? parentEmail;
                  parentPhone = profile['phone']?.toString() ?? parentPhone;
                  parentRelation = profile['relation']?.toString() ?? parentRelation;
                  parentCnic = profile['cnic']?.toString() ?? parentCnic;
                });
                if (dialogContext.mounted) Navigator.pop(dialogContext);
              } catch (error) {
                if (!mounted) return;
                ScaffoldMessenger.of(context).showSnackBar(
                  SnackBar(content: Text(error.toString()), behavior: SnackBarBehavior.floating),
                );
              }
            },
            child: const Text('Save'),
          ),
        ],
      ),
    );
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
                      32,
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
                            _buildProfileHeader(),

                            const SizedBox(height: 22),

                            _sectionTitle(
                              'Account Information',
                              'Your registered Parent account details',
                            ),

                            const SizedBox(height: 12),

                            _buildAccountCard(),

                            const SizedBox(height: 22),

                            _sectionTitle(
                              'Your CNIC',
                              'Upload a picture of your CNIC for the hostel',
                            ),

                            const SizedBox(height: 12),

                            const MyCnicUploadCard(),

                            const SizedBox(height: 22),

                            _sectionTitle(
                              _children.length > 1 ? 'Linked Children (${_children.length})' : 'Linked Child',
                              'Students connected with this account, in any hostel',
                            ),

                            const SizedBox(height: 12),

                            if (_children.isEmpty) _buildLinkedChildCard(),
                            for (final c in _children) ...[
                              _buildLinkedChildCard(c),
                              const SizedBox(height: 10),
                            ],

                            const SizedBox(height: 18),

                            _buildLogoutButton(),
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
          height: _videoController.value.size.height,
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
        18,
        8,
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.center,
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
              'Profile & Settings',
              overflow: TextOverflow.ellipsis,
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontSize: 18,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),

          IconButton(
            tooltip: 'Edit profile',
            onPressed: _showEditProfileDialog,
            icon: const Icon(
              Icons.edit_rounded,
              color: mint,
              size: 21,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildProfileHeader() {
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
      ),
      child: Column(
        children: [
          Container(
            width: 82,
            height: 82,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: Colors.white.withOpacity(.09),
              border: Border.all(
                color: mint,
                width: 1.5,
              ),
            ),
            child: const Icon(
              Icons.person_rounded,
              color: Colors.white,
              size: 50,
            ),
          ),

          const SizedBox(height: 14),

          Text(
            parentName,
            textAlign: TextAlign.center,
            style: GoogleFonts.dmSans(
              color: Colors.white,
              fontSize: 22,
              fontWeight: FontWeight.w800,
            ),
          ),

          const SizedBox(height: 4),

          Text(
            'Parent Account',
            style: GoogleFonts.dmSans(
              color: mint,
              fontSize: 12,
              fontWeight: FontWeight.w700,
            ),
          ),

          const SizedBox(height: 12),

          Container(
            padding: const EdgeInsets.symmetric(
              horizontal: 12,
              vertical: 7,
            ),
            decoration: BoxDecoration(
              color: green.withOpacity(.10),
              borderRadius: BorderRadius.circular(20),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Container(
                  width: 7,
                  height: 7,
                  decoration: const BoxDecoration(
                    color: green,
                    shape: BoxShape.circle,
                  ),
                ),
                const SizedBox(width: 6),
                Text(
                  'Account Active',
                  style: GoogleFonts.dmSans(
                    color: green,
                    fontSize: 10,
                    fontWeight: FontWeight.w700,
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

  Widget _buildAccountCard() {
    return _glassCard(
      child: Column(
        children: [
          _ProfileInfoRow(
            icon: Icons.person_outline_rounded,
            label: 'Parent Name',
            value: parentName,
          ),
          _ProfileInfoRow(
            icon: Icons.family_restroom_rounded,
            label: 'Relation with Child',
            value: parentRelation.isEmpty
                ? 'Not added'
                : '${parentRelation[0].toUpperCase()}${parentRelation.substring(1)}',
          ),
          _ProfileInfoRow(
            icon: Icons.email_outlined,
            label: 'Personal Email (optional)',
            value: parentEmail.isEmpty ? 'Not added' : parentEmail,
          ),
          _ProfileInfoRow(
            icon: Icons.phone_outlined,
            label: 'Phone Number',
            value: parentPhone.isEmpty ? 'Not added' : parentPhone,
          ),
          _ProfileInfoRow(
            icon: Icons.badge_outlined,
            label: 'CNIC',
            value: parentCnic.isEmpty ? 'Not added' : parentCnic,
            isLast: true,
          ),
        ],
      ),
    );
  }

  Widget _buildLinkedChildCard([Map<String, dynamic>? linked]) {
    final child = linked ?? _child;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(.32),
        borderRadius: BorderRadius.circular(22),
        border: Border.all(
          color: mint.withOpacity(.11),
        ),
      ),
      child: Row(
        children: [
          Container(
            width: 58,
            height: 58,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: teal.withOpacity(.12),
              border: Border.all(
                color: mint.withOpacity(.25),
              ),
            ),
            child: const Icon(
              Icons.person_rounded,
              color: Colors.white,
              size: 35,
            ),
          ),

          const SizedBox(width: 13),

          Expanded(
            child: Column(
              crossAxisAlignment:
                  CrossAxisAlignment.start,
              children: [
                Text(
                  child['name']?.toString() ?? 'No linked student',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.dmSans(
                    color: Colors.white,
                    fontSize: 14,
                    fontWeight: FontWeight.w800,
                  ),
                ),

                const SizedBox(height: 7),

                Text(
                  [
                    if ((child['relation'] ?? '').toString().isNotEmpty) 'You are their ${child['relation']}',
                    if (child['hostel_name'] != null) '${child['hostel_name']}',
                    child['room_number'] == null
                        ? 'Room not assigned'
                        : '${child['floor_label'] ?? 'Floor'} • Room ${child['room_number']} • Bed ${child['bed_number'] ?? '—'}',
                  ].join('\n'),
                  maxLines: 3,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.dmSans(
                    color: Colors.white38,
                    fontSize: 10,
                  ),
                ),
              ],
            ),
          ),

          const SizedBox(width: 8),

          const Icon(
            Icons.link_rounded,
            color: green,
            size: 20,
          ),
        ],
      ),
    );
  }

  Widget _buildSecurityCard() {
    return _glassCard(
      child: Column(
        children: [
          _settingsItem(
            icon: Icons.lock_outline_rounded,
            title: 'Change Password',
            subtitle: 'Update your Parent account password',
            onTap: () => showChangePasswordDialog(context),
          ),

          _divider(),

          _settingsItem(
            icon: Icons.privacy_tip_outlined,
            title: 'Privacy & Security',
            subtitle: 'Manage account security settings',
            onTap: () =>
                _showComingSoon('Privacy & Security'),
          ),

          _divider(),

          _settingsItem(
            icon: Icons.help_outline_rounded,
            title: 'Help & Support',
            subtitle: 'Contact hostel administration for help',
            onTap: () =>
                _showComingSoon('Help & Support'),
          ),
        ],
      ),
    );
  }

  Widget _settingsItem({
    required IconData icon,
    required String title,
    required String subtitle,
    required VoidCallback onTap,
  }) {
    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(14),
        child: Padding(
          padding: const EdgeInsets.symmetric(
            vertical: 12,
          ),
          child: Row(
            children: [
              Container(
                width: 40,
                height: 40,
                decoration: BoxDecoration(
                  color: mint.withOpacity(.07),
                  borderRadius:
                      BorderRadius.circular(13),
                ),
                child: Icon(
                  icon,
                  color: mint,
                  size: 20,
                ),
              ),

              const SizedBox(width: 11),

              Expanded(
                child: Column(
                  crossAxisAlignment:
                      CrossAxisAlignment.start,
                  children: [
                    Text(
                      title,
                      maxLines: 1,
                      overflow:
                          TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white,
                        fontSize: 12,
                        fontWeight:
                            FontWeight.w700,
                      ),
                    ),

                    const SizedBox(height: 2),

                    Text(
                      subtitle,
                      maxLines: 2,
                      overflow:
                          TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(
                        color: Colors.white38,
                        fontSize: 10,
                        height: 1.3,
                      ),
                    ),
                  ],
                ),
              ),

              const Icon(
                Icons.chevron_right_rounded,
                color: Colors.white24,
                size: 20,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildLogoutButton() {
    return SizedBox(
      width: double.infinity,
      child: OutlinedButton.icon(
        onPressed: _showLogoutDialog,
        icon: const Icon(
          Icons.logout_rounded,
          size: 19,
        ),
        label: Text(
          'Logout',
          style: GoogleFonts.dmSans(
            fontWeight: FontWeight.w700,
          ),
        ),
        style: OutlinedButton.styleFrom(
          foregroundColor: red,
          padding: const EdgeInsets.symmetric(
            vertical: 15,
          ),
          side: BorderSide(
            color: red.withOpacity(.32),
          ),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(17),
          ),
        ),
      ),
    );
  }

  Widget _glassCard({
    required Widget child,
  }) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(
        horizontal: 15,
        vertical: 3,
      ),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(.32),
        borderRadius: BorderRadius.circular(22),
        border: Border.all(
          color: mint.withOpacity(.10),
        ),
      ),
      child: child,
    );
  }

  Widget _divider() {
    return Divider(
      height: 1,
      color: Colors.white.withOpacity(.06),
    );
  }
}

class _ProfileInfoRow extends StatelessWidget {
  final IconData icon;
  final String label;
  final String value;
  final bool isLast;

  const _ProfileInfoRow({
    required this.icon,
    required this.label,
    required this.value,
    this.isLast = false,
  });

  @override
  Widget build(BuildContext context) {
    const mint = Color(0xFF85FFF2);

    return Container(
      padding: const EdgeInsets.symmetric(
        vertical: 13,
      ),
      decoration: BoxDecoration(
        border: isLast
            ? null
            : Border(
                bottom: BorderSide(
                  color: Colors.white.withOpacity(.06),
                ),
              ),
      ),
      child: Row(
        children: [
          Container(
            width: 38,
            height: 38,
            decoration: BoxDecoration(
              color: mint.withOpacity(.07),
              borderRadius: BorderRadius.circular(12),
            ),
            child: Icon(
              icon,
              color: mint,
              size: 19,
            ),
          ),

          const SizedBox(width: 11),

          SizedBox(
            width: 132,
            child: Text(
              label,
              softWrap: true,
              style: GoogleFonts.dmSans(
                color: Colors.white54,
                fontSize: 11,
              ),
            ),
          ),

          const SizedBox(width: 8),

          Expanded(
            child: Text(
              value,
              softWrap: true,
              textAlign: TextAlign.end,
              style: GoogleFonts.dmSans(
                color: Colors.white,
                fontSize: 11,
                height: 1.3,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
